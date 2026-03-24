from __future__ import annotations

import json
from typing import Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, ValidationError

from rag_engine import HybridRAG, create_chat_model


load_dotenv()


class MCQDraft(BaseModel):
    question: str = Field(description="Текст вопроса")
    options: list[str] = Field(min_length=4, max_length=4, description="Ровно 4 варианта ответа")
    correct_option_index: int = Field(ge=0, le=3)
    explanation: str = Field(description="Краткое объяснение, почему ответ верный")
    difficulty: Literal["beginner", "advanced", "expert"]
    source_ids: list[str] = Field(description="Например, ['S1', 'S2']")
    quality_notes: list[str] = Field(default_factory=list)


class CriticReview(BaseModel):
    verdict: Literal["approve", "revise", "reject"]
    faithfulness_score: int = Field(ge=1, le=5)
    difficulty_score: int = Field(ge=1, le=5)
    distractor_score: int = Field(ge=1, le=5)
    issues: list[str] = Field(default_factory=list)
    revised_question: Optional[MCQDraft] = None


class FinalTask(BaseModel):
    question: str
    options: list[str]
    correct_option_index: int
    correct_option_text: str
    explanation: str
    difficulty: str
    source_ids: list[str]
    sources: list[dict]
    critic_summary: dict


class GeneratorState(TypedDict, total=False):
    topic: str
    difficulty: str
    num_questions: int
    retrieved_docs: list[Document]
    context: str
    sources: list[dict]
    author_draft: MCQDraft
    critic_review: CriticReview
    final_task: FinalTask
    revision_count: int


class MultiAgentExamGenerator:
    def __init__(self, rag: HybridRAG):
        self.rag = rag
        self.author_llm = create_chat_model(temperature=0.4)
        self.critic_llm = create_chat_model(temperature=0.0)
        self.validator_llm = create_chat_model(temperature=0.0)
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(GeneratorState)
        graph.add_node("retrieve", self._retrieve_context)
        graph.add_node("author", self._author_node)
        graph.add_node("critic", self._critic_node)
        graph.add_node("validator", self._validator_node)

        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "author")
        graph.add_edge("author", "critic")
        graph.add_conditional_edges(
            "critic",
            self._route_after_critic,
            {
                "author": "author",
                "validator": "validator",
                "end": END,
            },
        )
        graph.add_edge("validator", END)
        return graph.compile()

    def _retrieve_context(self, state: GeneratorState) -> GeneratorState:
        docs = self.rag.retrieve(
            query=state["topic"],
            difficulty=state.get("difficulty"),
            k=8,
        )
        context, sources = self.rag.format_context(docs)
        return {
            "retrieved_docs": docs,
            "context": context,
            "sources": sources,
            "revision_count": state.get("revision_count", 0),
        }

    def _author_node(self, state: GeneratorState) -> GeneratorState:
        critique_block = ""
        if state.get("critic_review") and state["critic_review"].issues:
            critique_block = (
                "\nИсправь замечания критика:\n- "
                + "\n- ".join(state["critic_review"].issues)
            )
    
        prompt = ChatPromptTemplate.from_template(
            """
    Ты — Агент-Автор. Сгенерируй один качественный вопрос с 4 вариантами ответа.
    Работай только по контексту ниже. Не добавляй внешние факты.
    Вопрос должен соответствовать уровню сложности: {difficulty}.
    Цель: сделать задание, которое проверяет понимание, а не угадывание.
    
    Верни ответ строго в JSON-формате со следующими полями:
    - question: string
    - options: array из 4 строк
    - correct_option_index: integer от 0 до 3
    - explanation: string
    - difficulty: один из ["beginner", "advanced", "expert"]
    - source_ids: array строк, например ["S1", "S2"]
    - quality_notes: array строк
    
    Правила:
    - Только один правильный вариант.
    - Дистракторы должны быть правдоподобными, но опровергаться контекстом.
    - В explanation используй факты только из источников.
    - В source_ids перечисли реально использованные идентификаторы вроде S1, S2.
    - Не используй формулировки "все перечисленное" и "ничего из перечисленного".
    - Не описывай схему JSON и не задавай вопрос про поля ответа.
    {critique_block}
    
    Контекст:
    {context}
    """
        )
    
        response = self.author_llm.invoke(
            prompt.format_messages(
                difficulty=state["difficulty"],
                context=state["context"],
                critique_block=critique_block,
            )
        )
    
        content = response.content if hasattr(response, "content") else str(response)
        content = content.strip()
    
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:].strip()
    
        try:
            data = json.loads(content)
            draft = MCQDraft.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as e:
            raise ValueError(f"Автор вернул невалидный JSON: {e}\n\nRaw response:\n{content}")
    
        return {"author_draft": draft}

    def _critic_node(self, state: GeneratorState) -> GeneratorState:
        prompt = ChatPromptTemplate.from_template(
            """
    Ты — Агент-Критик. Проверь проект вопроса на соответствие источнику и уровню сложности.
    
    Верни ответ строго в JSON-формате с полями:
    - verdict: один из ["approve", "revise", "reject"]
    - faithfulness_score: integer от 1 до 5
    - difficulty_score: integer от 1 до 5
    - distractor_score: integer от 1 до 5
    - issues: массив строк
    - revised_question: null или объект с полями:
      - question: строка
      - options: массив из 4 строк
      - correct_option_index: integer от 0 до 3
      - explanation: строка
      - difficulty: один из ["beginner", "advanced", "expert"]
      - source_ids: массив строк
      - quality_notes: массив строк
    
    Критерии проверки:
    1. Faithfulness — вопрос, правильный ответ и explanation должны подтверждаться источниками.
    2. Difficulty — уровень сложности {difficulty} должен совпадать с запросом.
    3. Distractors — дистракторы должны быть правдоподобными и не дублировать друг друга.
    4. Question quality — вопрос должен быть однозначным и не опираться на скрытые предположения.
    
    Правила:
    - Если есть проблемы, верни verdict="revise" и по возможности предложи revised_question.
    - Если контекста недостаточно — verdict="reject".
    - Если все хорошо — verdict="approve".
    - Не добавляй никакого текста вне JSON.
    
    Источники:
    {context}
    
    Черновик автора:
    {draft_json}
    """
        )
    
        response = self.critic_llm.invoke(
            prompt.format_messages(
                difficulty=state["difficulty"],
                context=state["context"],
                draft_json=json.dumps(
                    state["author_draft"].model_dump(),
                    ensure_ascii=False,
                    indent=2,
                ),
            )
        )
    
        content = response.content if hasattr(response, "content") else str(response)
        content = content.strip()
    
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:].strip()
    
        try:
            data = json.loads(content)
            review = CriticReview.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as e:
            raise ValueError(f"Критик вернул невалидный JSON: {e}\n\nRaw response:\n{content}")
    
        next_revision_count = state.get("revision_count", 0)
        if review.verdict == "revise":
            next_revision_count += 1
    
        return {"critic_review": review, "revision_count": next_revision_count}

    def _validator_node(self, state: GeneratorState) -> GeneratorState:
        draft = state["author_draft"]
        review = state["critic_review"]
        if review.revised_question and review.verdict == "revise":
            draft = review.revised_question

        referenced = [src for src in state["sources"] if src["source_id"] in set(draft.source_ids)]
        if not referenced:
            referenced = state["sources"][:2]

        final_task = FinalTask(
            question=draft.question,
            options=draft.options,
            correct_option_index=draft.correct_option_index,
            correct_option_text=draft.options[draft.correct_option_index],
            explanation=draft.explanation,
            difficulty=draft.difficulty,
            source_ids=draft.source_ids,
            sources=referenced,
            critic_summary={
                "verdict": review.verdict,
                "faithfulness_score": review.faithfulness_score,
                "difficulty_score": review.difficulty_score,
                "distractor_score": review.distractor_score,
                "issues": review.issues,
            },
        )
        return {"final_task": final_task}

    def _route_after_critic(self, state: GeneratorState) -> str:
        review = state["critic_review"]
        revision_count = state.get("revision_count", 0)

        if review.verdict == "approve":
            return "validator"
        if review.verdict == "reject":
            return "end"
        if revision_count > 1:
            return "validator"
        return "author"

    def generate_one(self, topic: str, difficulty: str) -> FinalTask | None:
        result = self.graph.invoke(
            {
                "topic": topic,
                "difficulty": difficulty,
                "revision_count": 0,
            }
        )
        return result.get("final_task")

    def generate_many(self, topic: str, difficulty: str, num_questions: int = 3) -> list[FinalTask]:
        items: list[FinalTask] = []
        for i in range(num_questions):
            seed_topic = f"{topic}\nСгенерируй вариант №{i + 1}. Не дублируй предыдущие формулировки."
            item = self.generate_one(seed_topic, difficulty)
            if item:
                items.append(item)
        return items

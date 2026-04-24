from __future__ import annotations

import json
import re
from typing import Literal, Optional, TypedDict

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True), override=True)
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, ValidationError

from rag_engine import HybridRAG, create_chat_model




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
        shared_llm = create_chat_model(temperature=0.0)

        self.author_llm = shared_llm
        self.critic_llm = shared_llm
        self.validator_llm = shared_llm

        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(GeneratorState)
        graph.add_node("retrieve", self._retrieve_context)
        graph.add_node("author", self._author_node)
        graph.add_node("validator", self._validator_node)

        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "author")
        graph.add_edge("author", "validator")
        graph.add_edge("validator", END)

        return graph.compile()

    def _retrieve_context(self, state: GeneratorState) -> GeneratorState:
        docs = self.rag.retrieve(
            query=state["topic"],
            difficulty=state.get("difficulty"),
            k=3,
        )
        context, sources = self.rag.format_context(docs)
        return {
            "retrieved_docs": docs,
            "context": context,
            "sources": sources,
            "revision_count": state.get("revision_count", 0),
        }

    @staticmethod
    def _extract_first_json_object(text: str) -> str:
        text = (text or "").strip()

        if text.startswith("```"):
            text = text.strip()
            if text.startswith("```json"):
                text = text[7:]
            elif text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

        start = text.find("{")
        if start == -1:
            raise ValueError("В ответе модели не найден JSON-объект.")

        depth = 0
        in_string = False
        escape = False

        for i in range(start, len(text)):
            ch = text[i]

            if escape:
                escape = False
                continue

            if ch == "\\":
                escape = True
                continue

            if ch == '"':
                in_string = not in_string
                continue

            if in_string:
                continue

            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]

        raise ValueError("Не удалось корректно выделить JSON-объект из ответа модели.")
    
    @staticmethod
    def _response_to_text(response) -> str:
        content = response.content if hasattr(response, "content") else response

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(item.get("text", ""))
                else:
                    parts.append(getattr(item, "text", str(item)))
            return "".join(parts).strip()

        return str(content).strip()

    @staticmethod
    def _parse_mcq_draft(content: str, fallback_difficulty: str) -> MCQDraft:
        json_text = MultiAgentExamGenerator._extract_first_json_object(content)
        data = json.loads(json_text)
        data = MultiAgentExamGenerator._normalize_mcq_payload(
            data,
            fallback_difficulty=fallback_difficulty,
        )
        return MCQDraft.model_validate(data)

    @staticmethod
    def _normalize_mcq_payload(data: dict, fallback_difficulty: str) -> dict:
        if isinstance(data.get("quality_notes"), str):
            data["quality_notes"] = [data["quality_notes"]]
        if data.get("quality_notes") is None:
            data["quality_notes"] = []

        if isinstance(data.get("source_ids"), str):
            data["source_ids"] = [data["source_ids"]]
        if data.get("source_ids") is None:
            data["source_ids"] = []

        if "difficulty" not in data or not data.get("difficulty"):
            data["difficulty"] = fallback_difficulty

        return data

    def _author_node(self, state: GeneratorState) -> GeneratorState:
        critique_block = ""
        if state.get("critic_review") and state["critic_review"].issues:
            critique_block = (
                "\nИсправь замечания критика:\n- "
                + "\n- ".join(state["critic_review"].issues)
            )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "Ты — Агент-Автор. "
                        "Верни только один валидный JSON-объект. "
                        "Ответ должен начинаться с '{{' и заканчиваться '}}'. "
                        "Не добавляй markdown, пояснения, списки или текст вне JSON."
                    ),
                ),
                (
                    "human",
                    """
    Сгенерируй один качественный тестовый вопрос с 4 вариантами ответа.

    Тема запроса: {topic}
    Работай только по контексту ниже. Не добавляй внешние факты.
    Вопрос должен соответствовать уровню сложности: {difficulty}.
    Цель: сделать задание, которое проверяет понимание, а не угадывание.
    Если контекст содержит более сложный материал, упрости вопрос до уровня {difficulty}.

    Верни JSON со следующими полями:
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
    - Формулируй именно тестовый вопрос с одним однозначно правильным вариантом ответа.
    - Все 4 варианта должны быть очень короткими ответами, не длиннее 8 слов каждый.
    - Не копируй длинные названия проектов целиком в options.
    - explanation должен быть коротким, не длиннее 2 предложений.
    - question должен быть коротким, не длиннее 18 слов.
    - Пиши question, options и explanation только на русском языке.
    - Верни полный JSON до закрывающей фигурной скобки.
    {critique_block}

    Контекст:
    {context}
    """,
                ),
            ]
        )

        messages = prompt.format_messages(
            topic=state["topic"],
            difficulty=state["difficulty"],
            context=state["context"],
            critique_block=critique_block,
        )

        content = self._response_to_text(self.author_llm.invoke(messages))

        if not content:
            retry_messages = messages + [
                (
                    "human",
                    "Ответ был пустым. Верни только один валидный JSON-объект без пояснений."
                )
            ]
            content = self._response_to_text(self.author_llm.invoke(retry_messages))

        if not content:
            raise ValueError("Автор вернул пустой ответ.")

        try:
            draft = self._parse_mcq_draft(content, state["difficulty"])
            return {"author_draft": draft}
        except (json.JSONDecodeError, ValidationError, ValueError) as e:
            repair_prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        (
                            "Преобразуй сырой ответ в валидный JSON-объект. "
                            "Не добавляй текста вне JSON. "
                            "Не добавляй новых фактов."
                        ),
                    ),
                    (
                        "human",
                        """
    Схема JSON:
    {{
      "question": "string",
      "options": ["string", "string", "string", "string"],
      "correct_option_index": 0,
      "explanation": "string",
      "difficulty": "beginner|advanced|expert",
      "source_ids": ["S1"],
      "quality_notes": []
    }}

    Целевой уровень сложности: {difficulty}

    Сырой ответ:
    {raw_content}
    """,
                    ),
                ]
            )

            repair_messages = repair_prompt.format_messages(
                difficulty=state["difficulty"],
                raw_content=content,
            )

            repaired = self._response_to_text(self.validator_llm.invoke(repair_messages))
            if not repaired:
                raise ValueError(f"Автор вернул невалидный JSON: {e}\n\nRaw response:\n{content}")

            try:
                draft = self._parse_mcq_draft(repaired, state["difficulty"])
                return {"author_draft": draft}
            except (json.JSONDecodeError, ValidationError, ValueError) as repair_error:
                raise ValueError(
                    f"Автор вернул невалидный JSON после repair-попытки: {repair_error}\n\n"
                    f"Raw response:\n{content}\n\nRepaired response:\n{repaired}"
                )

    def _critic_node(self, state: GeneratorState) -> GeneratorState:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "Ты — Агент-Критик. "
                        "Верни только один валидный JSON-объект. "
                        "Не добавляй markdown, списки и пояснения вне JSON."
                    ),
                ),
                (
                    "human",
                    """
    Проверь проект вопроса на соответствие источнику, теме запроса и уровню сложности.

    Тема запроса:
    {topic}

    Верни JSON с полями:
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
    4. Question quality — вопрос должен быть однозначным.
    5. Topic alignment — вопрос должен соответствовать теме запроса.
    6. Language — вопрос, варианты и explanation должны быть только на русском языке.

    Правила:
    - Если вопрос не по теме — verdict="revise".
    - Если текст не на русском — verdict="revise".
    - Если есть проблемы, верни verdict="revise" и по возможности предложи revised_question.
    - Если контекста недостаточно — verdict="reject".
    - Если все хорошо — verdict="approve".

    Источники:
    {context}

    Черновик автора:
    {draft_json}
    """,
                ),
            ]
        )

        messages = prompt.format_messages(
            topic=state["topic"],
            difficulty=state["difficulty"],
            context=state["context"],
            draft_json=json.dumps(
                state["author_draft"].model_dump(),
                ensure_ascii=False,
                indent=2,
            ),
        )

        content = self._response_to_text(self.critic_llm.invoke(messages))

        if not content:
            retry_messages = messages + [
                (
                    "human",
                    'Ответ был пустым. Верни только валидный JSON. '
                    'Если не можешь проверить, верни reject.'
                )
            ]
            content = self._response_to_text(self.critic_llm.invoke(retry_messages))

        if not content:
            review = CriticReview(
                verdict="reject",
                faithfulness_score=1,
                difficulty_score=1,
                distractor_score=1,
                issues=["critic returned empty response"],
                revised_question=None,
            )
        else:
            try:
                json_text = self._extract_first_json_object(content)
                data = json.loads(json_text)

                if isinstance(data.get("revised_question"), dict):
                    data["revised_question"] = self._normalize_mcq_payload(
                        data["revised_question"],
                        fallback_difficulty=state["difficulty"],
                    )

                review = CriticReview.model_validate(data)
            except (json.JSONDecodeError, ValidationError, ValueError) as e:
                review = CriticReview(
                    verdict="reject",
                    faithfulness_score=1,
                    difficulty_score=1,
                    distractor_score=1,
                    issues=[f"critic invalid json: {str(e)}"],
                    revised_question=None,
                )

        if review.verdict == "approve":
            if (
                review.faithfulness_score < 4
                or review.difficulty_score < 4
                or review.distractor_score < 4
            ):
                review = CriticReview(
                    verdict="revise",
                    faithfulness_score=review.faithfulness_score,
                    difficulty_score=review.difficulty_score,
                    distractor_score=review.distractor_score,
                    issues=review.issues or ["critic scores are too low for approve verdict"],
                    revised_question=review.revised_question,
                )

        if review.verdict == "revise" and not review.issues and review.revised_question is None:
            review.issues = ["critic requested revision but provided no concrete issues"]

        next_revision_count = state.get("revision_count", 0)
        if review.verdict == "revise":
            next_revision_count += 1

        return {"critic_review": review, "revision_count": next_revision_count}

    def _validator_node(self, state: GeneratorState) -> GeneratorState:
        draft = state["author_draft"]
        review = state.get("critic_review")

        if review and review.revised_question and review.verdict == "revise":
            draft = review.revised_question

        referenced = [src for src in state["sources"] if src["source_id"] in set(draft.source_ids)]
        if not referenced:
            referenced = state["sources"][:2]

        source_label_map: dict[str, str] = {}
        for src in state["sources"]:
            source_id = src.get("source_id")
            source_name = src.get("source") or src.get("source_path") or source_id
            page = src.get("page")
            if page:
                source_label_map[source_id] = f"{source_name}, стр. {page}"
            else:
                source_label_map[source_id] = str(source_name)

        def replace_source_ids(text: str) -> str:
            if not text:
                return text
            for source_id, label in source_label_map.items():
                text = text.replace(source_id, label)
            return text

        final_task = FinalTask(
            question=replace_source_ids(draft.question),
            options=draft.options,
            correct_option_index=draft.correct_option_index,
            correct_option_text=draft.options[draft.correct_option_index],
            explanation=replace_source_ids(draft.explanation),
            difficulty=draft.difficulty,
            source_ids=draft.source_ids,
            sources=referenced,
            critic_summary={
                "verdict": review.verdict if review else "skipped",
                "faithfulness_score": review.faithfulness_score if review else None,
                "difficulty_score": review.difficulty_score if review else None,
                "distractor_score": review.distractor_score if review else None,
                "issues": review.issues if review else [],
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
        try:
            result = self.graph.invoke(
                {
                    "topic": topic,
                    "difficulty": difficulty,
                    "revision_count": 0,
                }
            )
            print("[GRAPH RESULT KEYS]", list(result.keys()))
            return result.get("final_task")
        except Exception as e:
            print(f"[generate_one] error: {e}")
            return None

    def generate_many(self, topic: str, difficulty: str, num_questions: int = 3) -> list[FinalTask]:
        items: list[FinalTask] = []
        seen_questions: set[str] = set()

        max_attempts = num_questions * 4
        attempts = 0

        while len(items) < num_questions and attempts < max_attempts:
            attempts += 1
            item = self.generate_one(topic, difficulty)
            if not item:
                continue

            normalized_question = re.sub(r"\s+", " ", item.question.strip().lower())
            if normalized_question in seen_questions:
                continue

            seen_questions.add(normalized_question)
            items.append(item)

        return items
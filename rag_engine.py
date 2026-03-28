from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

try:
    from langchain_anthropic import ChatAnthropic
except Exception:  # pragma: no cover
    ChatAnthropic = None

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except Exception:
    HuggingFaceEmbeddings = None

from ingestion import load_index_documents


load_dotenv()


def create_embeddings():
    provider = os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower()
    if provider == "huggingface":
        if HuggingFaceEmbeddings is None:
            raise ImportError("HuggingFaceEmbeddings недоступен.")
        return HuggingFaceEmbeddings(
            model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
            model_kwargs={"device": os.getenv("EMBEDDING_DEVICE", "cpu")},
            encode_kwargs={"normalize_embeddings": True},
        )
    return OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        api_key=os.getenv("OPENAI_API_KEY"),
    )


def create_chat_model(temperature: float = 0.1):
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()

    if provider in {"gemini", "google"}:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Не задан GEMINI_API_KEY для Gemini API.")

        return ChatOpenAI(
            model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3-flash-preview"),
            api_key=api_key,
            base_url=os.getenv(
                "GEMINI_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta/openai/",
            ),
            temperature=temperature,
        )

    if provider == "anthropic":
        if ChatAnthropic is None:
            raise ImportError("Установите langchain-anthropic для Anthropic API.")
        return ChatAnthropic(
            model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"),
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            temperature=temperature,
            max_tokens=2500,
        )

    return ChatOpenAI(
        model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        temperature=temperature,
    )


class HybridRAG:
    def __init__(
        self,
        index_dir: str | Path,
        semantic_k: int = 8,
        keyword_k: int = 8,
        semantic_weight: float = 0.65,
        keyword_weight: float = 0.35,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.storage_dir = self.index_dir.parent
        self.semantic_k = semantic_k
        self.keyword_k = keyword_k
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight

        self.documents = load_index_documents(self.index_dir)
        self.embeddings = create_embeddings()

        # Общий индекс
        self.vectorstore = FAISS.load_local(
            str(self.index_dir / "faiss_index"),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        self.keyword_retriever = BM25Retriever.from_documents(self.documents)
        self.keyword_retriever.k = keyword_k

        # Документы и ретриверы по сложности
        self.docs_by_difficulty: dict[str, list[Document]] = {}
        self.vectorstores_by_difficulty: dict[str, FAISS] = {}
        self.keyword_retrievers_by_difficulty: dict[str, BM25Retriever] = {}

        for diff in ("beginner", "advanced", "expert"):
            subset = [
                doc for doc in self.documents
                if doc.metadata.get("difficulty_code") == diff
            ]
            self.docs_by_difficulty[diff] = subset

            if not subset:
                continue

            self.vectorstores_by_difficulty[diff] = self._load_or_build_difficulty_index(
                difficulty=diff,
                documents=subset,
            )

            kw = BM25Retriever.from_documents(subset)
            kw.k = keyword_k
            self.keyword_retrievers_by_difficulty[diff] = kw

    def _difficulty_index_path(self, difficulty: str) -> Path:
        return self.storage_dir / f"index_{difficulty}"

    def _load_or_build_difficulty_index(
        self,
        difficulty: str,
        documents: list[Document],
    ) -> FAISS:
        index_path = self._difficulty_index_path(difficulty)

        faiss_file = index_path / "index.faiss"
        pkl_file = index_path / "index.pkl"

        if faiss_file.exists() and pkl_file.exists():
            return FAISS.load_local(
                str(index_path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )

        index_path.mkdir(parents=True, exist_ok=True)
        vectorstore = FAISS.from_documents(documents, self.embeddings)
        vectorstore.save_local(str(index_path))
        return vectorstore

    def retrieve(
        self,
        query: str,
        k: int = 6,
        difficulty: Optional[str] = None,
        filters: Optional[dict] = None,
    ) -> list[Document]:
        if difficulty:
            candidate_docs = self.docs_by_difficulty.get(difficulty, [])
            if not candidate_docs:
                return []

            vectorstore = self.vectorstores_by_difficulty.get(difficulty)
            keyword_retriever = self.keyword_retrievers_by_difficulty.get(difficulty)

            if vectorstore is None or keyword_retriever is None:
                return []
        else:
            candidate_docs = self.documents
            vectorstore = self.vectorstore
            keyword_retriever = self.keyword_retriever

        semantic_k = min(max(self.semantic_k, k * 2), len(candidate_docs))
        keyword_k = min(max(self.keyword_k, k * 2), len(candidate_docs))

        semantic = vectorstore.similarity_search_with_relevance_scores(
            query,
            k=semantic_k,
        )
        lexical = keyword_retriever.invoke(query)

        merged: dict[str, dict] = {}

        for rank, (doc, score) in enumerate(semantic, start=1):
            key = doc.metadata["chunk_id"]
            merged.setdefault(
                key,
                {"doc": doc, "semantic": 0.0, "keyword": 0.0, "rank_bonus": 0.0},
            )
            merged[key]["semantic"] = float(score)
            merged[key]["rank_bonus"] += 1.0 / (50 + rank)

        lexical_slice = lexical[:keyword_k]
        denom = max(1, len(lexical_slice))

        for rank, doc in enumerate(lexical_slice, start=1):
            key = doc.metadata["chunk_id"]
            merged.setdefault(
                key,
                {"doc": doc, "semantic": 0.0, "keyword": 0.0, "rank_bonus": 0.0},
            )
            merged[key]["keyword"] = 1 - ((rank - 1) / denom)
            merged[key]["rank_bonus"] += 1.0 / (50 + rank)

        results: list[tuple[Document, float]] = []
        for item in merged.values():
            doc = item["doc"]

            if filters and not self._doc_matches_filters(doc, filters):
                continue

            final_score = (
                item["semantic"] * self.semantic_weight
                + item["keyword"] * self.keyword_weight
                + item["rank_bonus"]
            )
            doc.metadata["hybrid_score"] = round(final_score, 6)
            results.append((doc, final_score))

        results.sort(key=lambda pair: pair[1], reverse=True)
        return [doc for doc, _ in results[:k]]

    @staticmethod
    def _doc_matches_filters(doc: Document, filters: dict) -> bool:
        for key, expected in filters.items():
            value = doc.metadata.get(key)
            if isinstance(expected, (list, tuple, set)):
                if value not in expected:
                    return False
            elif value != expected:
                return False
        return True

    @staticmethod
    def format_context(docs: Iterable[Document]) -> tuple[str, list[dict]]:
        snippets: list[str] = []
        sources: list[dict] = []

        for idx, doc in enumerate(docs, start=1):
            source_id = f"S{idx}"
            meta = doc.metadata

            source_title = meta.get("source") or meta.get("source_path") or f"Источник {idx}"
            page = meta.get("page")
            difficulty = meta.get("difficulty_ru")

            snippets.append(
                f"[{source_id}] {source_title} | стр. {page} | уровень: {difficulty}\n"
                f"{meta.get('raw_text', doc.page_content)}"
            )

            sources.append(
                {
                    "source_id": source_id,
                    "source": source_title,
                    "source_path": meta.get("source_path"),
                    "page": page,
                    "difficulty": difficulty,
                    "topic_label": meta.get("topic_label"),
                    "chunk_id": meta.get("chunk_id"),
                    "score": meta.get("hybrid_score"),
                    "display_name": f"{source_title}, стр. {page}",
                }
            )

        return "\n\n".join(snippets), sources

    def grounded_answer(self, query: str, difficulty: Optional[str] = None, k: int = 6) -> dict:
        docs = self.retrieve(query=query, k=k, difficulty=difficulty)
        context, sources = self.format_context(docs)
        llm = create_chat_model(temperature=0.0)
        prompt = f"""
Ты отвечаешь только по приведенным источникам.
Если информации недостаточно, честно скажи об этом.
Всегда ссылайся на источники в формате [S1], [S2].

Вопрос:
{query}

Контекст:
{context}
"""
        answer = llm.invoke(prompt).content
        return {"answer": answer, "sources": sources, "documents": docs}

    def get_stats(self) -> dict:
        counts: dict[str, int] = {}
        for doc in self.documents:
            diff = doc.metadata.get("difficulty_ru", "Не указан")
            counts[diff] = counts.get(diff, 0) + 1

        difficulty_indexes = {
            diff: len(docs)
            for diff, docs in self.docs_by_difficulty.items()
        }

        return {
            "documents": len(self.documents),
            "difficulty_distribution": counts,
            "difficulty_indexes": difficulty_indexes,
            "index_dir": str(self.index_dir),
        }

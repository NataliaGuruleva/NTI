from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Optional
from functools import lru_cache

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True), override=True)

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

try:
    from langchain_anthropic import ChatAnthropic
except Exception:  # pragma: no cover
    ChatAnthropic = None

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except Exception:
    HuggingFaceEmbeddings = None

try:
    from langchain_ollama import ChatOllama
except Exception:
    ChatOllama = None

from ingestion import load_index_documents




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

@lru_cache(maxsize=1)
def _get_cached_local_hf_chat_model():
    model_id = os.getenv("HF_LOCAL_MODEL", "Qwen/Qwen2.5-14B-Instruct")
    max_new_tokens = int(os.getenv("HF_LOCAL_MAX_NEW_TOKENS", "260"))
    do_sample = os.getenv("HF_LOCAL_DO_SAMPLE", "false").strip().lower() == "true"
    hf_temperature = float(os.getenv("HF_LOCAL_TEMPERATURE", "0.0"))

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype="auto",
        device_map="auto",
    )

    text_gen_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=hf_temperature if do_sample else None,
        return_full_text=False,
    )

    llm = HuggingFacePipeline(pipeline=text_gen_pipeline)
    return ChatHuggingFace(llm=llm)

def create_chat_model(temperature: float = 0.1):
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()

    if provider == "local_hf":
        return _get_cached_local_hf_chat_model()

    if provider == "ollama":
        if ChatOllama is None:
            raise ImportError("Install langchain-ollama for Ollama.")

        model_name = os.getenv("OLLAMA_MODEL")
        if not model_name:
            raise ValueError("OLLAMA_MODEL is not set for Ollama.")

        return ChatOllama(
            model=model_name,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
        )


class HybridRAG:
    def __init__(
        self,
        index_dir: str | Path,
        semantic_k: int = 12,
        keyword_k: int = 12,
        final_k: int = 6,
        semantic_weight: float = 0.55,
        keyword_weight: float = 0.45,
        rerank_enabled: bool = False,
        difficulty_bonus: float = 0.10,
        topic_bonus: float = 0.20,
        fact_density_bonus: float = 0.03
    ) -> None:
        self.index_dir = Path(index_dir)
        self.storage_dir = self.index_dir.parent
        self.semantic_k=semantic_k
        self.keyword_k=keyword_k
        self.final_k=final_k
        self.semantic_weight=semantic_weight
        self.keyword_weight=keyword_weight
        self.rerank_enabled=rerank_enabled
        self.difficulty_bonus = difficulty_bonus
        self.topic_bonus = topic_bonus
        self.fact_density_bonus = fact_density_bonus
        self.documents = load_index_documents(self.index_dir)
        self.embeddings = create_embeddings()

        self.vectorstore = FAISS.load_local(
            str(self.index_dir / "faiss_index"),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        self.keyword_retriever = BM25Retriever.from_documents(self.documents)
        self.keyword_retriever.k = self.keyword_k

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
            kw.k = self.keyword_k
            self.keyword_retrievers_by_difficulty[diff] = kw

        self.last_retrieval_log: list[dict] = []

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
    def _tokenize_query(query: str) -> set[str]:
        tokens = re.findall(r"\w+", query.lower())
        return {t for t in tokens if len(t) >= 3}

    @staticmethod
    def _topic_overlap_score(query: str, doc: Document) -> float:
        query_tokens = HybridRAG._tokenize_query(query)
        if not query_tokens:
            return 0.0

        text = (
            (doc.metadata.get("topic_label") or "")
            + " "
            + (doc.metadata.get("raw_text") or doc.page_content[:500])
        ).lower()

        overlap = sum(1 for token in query_tokens if token in text)
        return overlap / max(1, len(query_tokens))

    @staticmethod
    def _fact_density_score(text: str) -> float:
        if not text:
            return 0.0

        sentences = re.split(r"[.!?]\s+|\n+", text)
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            return 0.0

        numeric_hits = sum(bool(re.search(r"\d", s)) for s in sentences)
        uppercase_hits = sum(bool(re.search(r"[A-ZА-ЯЁ]{2,}", s)) for s in sentences)
        colon_hits = sum(":" in s for s in sentences)
        bullet_hits = sum(s.startswith("- ") for s in sentences)

        raw_score = (numeric_hits + uppercase_hits + colon_hits + bullet_hits) / max(1, len(sentences))
        return min(raw_score, 1.0)

    def _select_retrievers(self, difficulty: Optional[str]):
        if difficulty:
            candidate_docs = self.docs_by_difficulty.get(difficulty, [])
            if not candidate_docs:
                return [], None, None

            vectorstore = self.vectorstores_by_difficulty.get(difficulty)
            keyword_retriever = self.keyword_retrievers_by_difficulty.get(difficulty)

            if vectorstore is None or keyword_retriever is None:
                return [], None, None

            return candidate_docs, vectorstore, keyword_retriever

        return self.documents, self.vectorstore, self.keyword_retriever

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        difficulty: Optional[str] = None,
        filters: Optional[dict] = None,
    ) -> list[Document]:
        final_k = k or self.final_k

        candidate_docs, vectorstore, keyword_retriever = self._select_retrievers(difficulty)
        if not candidate_docs or vectorstore is None or keyword_retriever is None:
            self.last_retrieval_log = []
            return []

        semantic_k = min(max(self.semantic_k, final_k * 2), len(candidate_docs))
        keyword_k = min(max(self.keyword_k, final_k * 2), len(candidate_docs))

        # Этап 1: hybrid retrieve top-N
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
                {
                    "doc": doc,
                    "semantic": 0.0,
                    "keyword": 0.0,
                    "semantic_rank": None,
                    "keyword_rank": None,
                    "rank_bonus": 0.0,
                },
            )
            merged[key]["semantic"] = float(score)
            merged[key]["semantic_rank"] = rank
            merged[key]["rank_bonus"] += 1.0 / (50 + rank)

        lexical_slice = lexical[:keyword_k]
        denom = max(1, len(lexical_slice))

        for rank, doc in enumerate(lexical_slice, start=1):
            key = doc.metadata["chunk_id"]
            merged.setdefault(
                key,
                {
                    "doc": doc,
                    "semantic": 0.0,
                    "keyword": 0.0,
                    "semantic_rank": None,
                    "keyword_rank": None,
                    "rank_bonus": 0.0,
                },
            )
            merged[key]["keyword"] = 1 - ((rank - 1) / denom)
            merged[key]["keyword_rank"] = rank
            merged[key]["rank_bonus"] += 1.0 / (50 + rank)

        # Этап 2: rerank top-N -> top-K
        results: list[tuple[Document, float]] = []
        logs: list[dict] = []

        for item in merged.values():
            doc = item["doc"]

            if filters and not self._doc_matches_filters(doc, filters):
                continue

            semantic_score = item["semantic"]
            keyword_score = item["keyword"]

            hybrid_score = (
                semantic_score * self.semantic_weight
                + keyword_score * self.keyword_weight
                + item["rank_bonus"]
            )

            difficulty_match = 1.0 if difficulty and doc.metadata.get("difficulty_code") == difficulty else 0.0
            topic_overlap = self._topic_overlap_score(query, doc)
            fact_density = self._fact_density_score(doc.metadata.get("raw_text", doc.page_content))

            rerank_score = hybrid_score
            if self.rerank_enabled:
                rerank_score = (
                    hybrid_score
                    + difficulty_match * self.difficulty_bonus
                    + topic_overlap * self.topic_bonus
                    + fact_density * self.fact_density_bonus
                )

            reasons = []
            if semantic_score > 0:
                reasons.append("semantic_match")
            if keyword_score > 0:
                reasons.append("keyword_match")

            if self.rerank_enabled:
                if difficulty_match > 0:
                    reasons.append("difficulty_match")
                if topic_overlap > 0.2:
                    reasons.append("topic_overlap")
                if fact_density > 0.2:
                    reasons.append("fact_dense_chunk")

            doc.metadata["semantic_score"] = round(semantic_score, 6)
            doc.metadata["keyword_score"] = round(keyword_score, 6)
            doc.metadata["topic_overlap_score"] = round(topic_overlap, 6)
            doc.metadata["fact_density_score"] = round(fact_density, 6)
            doc.metadata["hybrid_score"] = round(hybrid_score, 6)
            doc.metadata["rerank_score"] = round(rerank_score, 6)
            doc.metadata["retrieval_reasons"] = reasons

            results.append((doc, rerank_score))

            logs.append(
                {
                    "chunk_id": doc.metadata.get("chunk_id"),
                    "source_path": doc.metadata.get("source_path"),
                    "page": doc.metadata.get("page"),
                    "difficulty": doc.metadata.get("difficulty_ru"),
                    "semantic_score": round(semantic_score, 6),
                    "keyword_score": round(keyword_score, 6),
                    "topic_overlap_score": round(topic_overlap, 6),
                    "fact_density_score": round(fact_density, 6),
                    "hybrid_score": round(hybrid_score, 6),
                    "rerank_score": round(rerank_score, 6),
                    "reasons": reasons,
                }
            )

        results.sort(key=lambda pair: pair[1], reverse=True)
        logs.sort(key=lambda row: row["rerank_score"], reverse=True)

        self.last_retrieval_log = logs[:final_k]
        return [doc for doc, _ in results[:final_k]]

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
                    "score": meta.get("rerank_score", meta.get("hybrid_score")),
                    "semantic_score": meta.get("semantic_score"),
                    "keyword_score": meta.get("keyword_score"),
                    "topic_overlap_score": meta.get("topic_overlap_score"),
                    "fact_density_score": meta.get("fact_density_score"),
                    "retrieval_reasons": meta.get("retrieval_reasons", []),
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
        return {
            "answer": answer,
            "sources": sources,
            "documents": docs,
            "retrieval_log": self.last_retrieval_log,
        }

    def get_retrieval_log(self) -> list[dict]:
        return self.last_retrieval_log

    def save_retrieval_log(self, output_path: str | Path) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.last_retrieval_log, f, ensure_ascii=False, indent=2)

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
            "retrieval_config": asdict(self.config),
        }
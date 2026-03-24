from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

import fitz  # PyMuPDF
import pymupdf4llm
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except Exception:  # pragma: no cover
    HuggingFaceEmbeddings = None


load_dotenv()


DIFFICULTY_MAP = {
    "для новичков": ("Новичок", "beginner", 1),
    "для продвинутых": ("Продвинутый", "advanced", 2),
    "для профи": ("Профи", "expert", 3),
}

HEADER_FOOTER_PATTERNS = [
    r"^\s*технологический суверенитет\s*$",
    r"^\s*глава\s+\d+.*$",
    r"^\s*слайды из презентации.*$",
    r"^\s*видеозапись лекции\s*$",
    r"^\s*\d+\s*$",
]


@dataclass
class SourceRecord:
    pdf_path: str
    relative_path: str
    difficulty_ru: str
    difficulty_code: str
    difficulty_rank: int
    level_root: str
    topic_path: list[str]
    file_hash: str


@dataclass
class IngestionStats:
    pdf_files: int
    page_docs: int
    chunks: int
    index_dir: str


def detect_embedding_device() -> str:
    requested = os.getenv("EMBEDDING_DEVICE", "auto").strip().lower()
    if requested and requested != "auto":
        return requested

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass

    return "cpu"


class EmbeddingFactory:
    @staticmethod
    def create():
        provider = os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower()
        if provider == "huggingface":
            if HuggingFaceEmbeddings is None:
                raise ImportError(
                    "Для EMBEDDING_PROVIDER=huggingface нужен langchain-community с HuggingFaceEmbeddings."
                )

            model_name = os.getenv(
                "EMBEDDING_MODEL",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            )
            device = detect_embedding_device()
            batch_size = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))
            return HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": device},
                encode_kwargs={
                    "normalize_embeddings": True,
                    "batch_size": int(os.getenv("EMBEDDING_BATCH_SIZE", "64")),
                },
                show_progress=False,
            )

        model_name = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Не задан OPENAI_API_KEY для OpenAI-эмбеддингов.")
        return OpenAIEmbeddings(model=model_name, api_key=api_key)


class NTIIngestor:
    def __init__(
        self,
        data_root: str | Path,
        index_dir: str | Path,
        chunk_size: int = 1200,
        chunk_overlap: int = 200,
    ) -> None:
        self.data_root = Path(data_root)
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n## ", "\n### ", "\n- ", "\n", ". ", " ", ""],
        )

    def discover_sources(self) -> list[SourceRecord]:
        records: list[SourceRecord] = []
        for pdf_path in sorted(self.data_root.rglob("*.pdf")):
            relative = pdf_path.relative_to(self.data_root)
            parts = list(relative.parts)
            if not parts:
                continue

            root_name = parts[0].strip().lower()
            difficulty_ru, difficulty_code, difficulty_rank = DIFFICULTY_MAP.get(
                root_name,
                ("Не указан", "unknown", 0),
            )
            records.append(
                SourceRecord(
                    pdf_path=str(pdf_path),
                    relative_path=str(relative),
                    difficulty_ru=difficulty_ru,
                    difficulty_code=difficulty_code,
                    difficulty_rank=difficulty_rank,
                    level_root=parts[0],
                    topic_path=parts[:-1],
                    file_hash=self._sha1_file(pdf_path),
                )
            )
        return records

    def build(self) -> IngestionStats:
        sources = self.discover_sources()
        page_docs: list[Document] = []

        for source in sources:
            page_docs.extend(self._ingest_single_pdf(source))

        chunk_docs = self._chunk_documents(page_docs)
        self._save_documents(chunk_docs)
        self._save_sources(sources)
        self._build_faiss(chunk_docs)

        stats = IngestionStats(
            pdf_files=len(sources),
            page_docs=len(page_docs),
            chunks=len(chunk_docs),
            index_dir=str(self.index_dir),
        )
        with open(self.index_dir / "stats.json", "w", encoding="utf-8") as f:
            json.dump(asdict(stats), f, ensure_ascii=False, indent=2)
        return stats

    def _ingest_single_pdf(self, source: SourceRecord) -> list[Document]:
        pdf_path = Path(source.pdf_path)
        pages = self._extract_pages_markdown(pdf_path)
        docs: list[Document] = []

        for page_number, page_text in pages:
            cleaned_text = self._clean_page_text(page_text)
            if len(cleaned_text.strip()) < 80:
                continue

            topic_label = " > ".join(source.topic_path) if source.topic_path else source.level_root
            enriched_text = (
                f"Уровень сложности: {source.difficulty_ru}. "
                f"Тематический путь: {topic_label}. "
                f"Источник: {Path(source.relative_path).name}.\n\n"
                f"{cleaned_text}"
            )
            metadata = {
                "source": Path(source.relative_path).name,
                "source_path": source.relative_path,
                "page": page_number,
                "difficulty_ru": source.difficulty_ru,
                "difficulty_code": source.difficulty_code,
                "difficulty_rank": source.difficulty_rank,
                "level_root": source.level_root,
                "topic_path": source.topic_path,
                "topic_label": topic_label,
                "file_hash": source.file_hash,
                "raw_text": cleaned_text,
                "record_type": "page",
            }
            docs.append(Document(page_content=enriched_text, metadata=metadata))
        return docs

    def _extract_pages_markdown(self, pdf_path: Path) -> list[tuple[int, str]]:
        try:
            page_chunks = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
            parsed = self._normalize_page_chunks(page_chunks)
            if parsed:
                return parsed
        except Exception:
            pass

        try:
            with fitz.open(pdf_path) as doc:
                pages: list[tuple[int, str]] = []
                for i in range(doc.page_count):
                    try:
                        page_md = pymupdf4llm.to_markdown(str(pdf_path), pages=[i])
                    except Exception:
                        page_md = doc.load_page(i).get_text("text")
                    pages.append((i + 1, page_md or ""))
                if any(text.strip() for _, text in pages):
                    return pages
        except Exception:
            pass

        with fitz.open(pdf_path) as doc:
            return [(i + 1, doc.load_page(i).get_text("text")) for i in range(doc.page_count)]

    @staticmethod
    def _normalize_page_chunks(page_chunks: Any) -> list[tuple[int, str]]:
        pages: list[tuple[int, str]] = []
        if not isinstance(page_chunks, list):
            return pages
        for idx, item in enumerate(page_chunks, start=1):
            if isinstance(item, str):
                pages.append((idx, item))
                continue
            if isinstance(item, dict):
                text = (
                    item.get("text")
                    or item.get("md")
                    or item.get("markdown")
                    or item.get("content")
                    or ""
                )
                page_number = item.get("page") or item.get("page_number") or idx
                pages.append((int(page_number), text))
        return pages

    def _clean_page_text(self, text: str) -> str:
        text = text.replace("\u00ad", "")
        text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
        text = text.replace("\r", "\n")
        lines = [line.strip() for line in text.splitlines()]
        lines = [line for line in lines if line]
        lines = [line for line in lines if not self._is_header_or_footer(line)]

        normalized: list[str] = []
        for line in lines:
            line = re.sub(r"\s+", " ", line)
            if self._looks_like_slide_bullet(line):
                normalized.append(f"- {line.lstrip('-•·▪◦').strip()}")
            else:
                normalized.append(line)

        text = "\n".join(normalized)
        text = re.sub(r"(?<![\n\-])\n(?![\n\-])", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _looks_like_slide_bullet(line: str) -> bool:
        return bool(re.match(r"^[-•·▪◦]\s*", line)) or (len(line) < 90 and line.endswith(":"))

    @staticmethod
    def _is_header_or_footer(line: str) -> bool:
        lower = line.lower().strip()
        return any(re.match(pattern, lower) for pattern in HEADER_FOOTER_PATTERNS)

    def _chunk_documents(self, page_docs: list[Document]) -> list[Document]:
        chunk_docs = self.splitter.split_documents(page_docs)
        for idx, doc in enumerate(chunk_docs):
            doc.metadata["chunk_id"] = f"chunk-{idx:06d}"
            doc.metadata["record_type"] = "chunk"
        return chunk_docs

    def _build_faiss(self, documents: list[Document]) -> None:
        embeddings = EmbeddingFactory.create()
        vectorstore = FAISS.from_documents(documents, embeddings)
        vectorstore.save_local(str(self.index_dir / "faiss_index"))

    def _save_documents(self, documents: Iterable[Document]) -> None:
        docs_path = self.index_dir / "documents.jsonl"
        with open(docs_path, "w", encoding="utf-8") as f:
            for doc in documents:
                row = {
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _save_sources(self, sources: list[SourceRecord]) -> None:
        with open(self.index_dir / "sources.json", "w", encoding="utf-8") as f:
            json.dump([asdict(src) for src in sources], f, ensure_ascii=False, indent=2)

    @staticmethod
    def _sha1_file(path: Path) -> str:
        sha1 = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha1.update(chunk)
        return sha1.hexdigest()


def load_index_documents(index_dir: str | Path) -> list[Document]:
    index_dir = Path(index_dir)
    docs: list[Document] = []
    docs_path = index_dir / "documents.jsonl"
    if not docs_path.exists():
        raise FileNotFoundError(f"Не найден файл {docs_path}. Сначала запустите ingestion.")

    with open(docs_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs.append(Document(page_content=row["page_content"], metadata=row["metadata"]))
    return docs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Построение индекса для НТИ PDF-архива")
    parser.add_argument("--data-root", required=True, help="Корень каталога с PDF")
    parser.add_argument("--index-dir", default="./storage/index", help="Куда сохранить индекс")
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ingestor = NTIIngestor(
        data_root=args.data_root,
        index_dir=args.index_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    stats = ingestor.build()
    print(json.dumps(asdict(stats), ensure_ascii=False, indent=2))

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True), override=True)

from agents import MultiAgentExamGenerator
from ingestion import NTIIngestor
from rag_engine import HybridRAG




st.set_page_config(page_title="NTI Multi-Agent RAG", page_icon="🛰️", layout="wide")

DIFFICULTY_LABELS = {
    "beginner": "Для новичков",
    "advanced": "Для продвинутых",
    "expert": "Для профи",
}


def init_state() -> None:
    defaults = {
        "generated_items": [],
        "index_ready": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

@st.cache_resource
def get_rag(index_dir: str) -> HybridRAG:
    return HybridRAG(index_dir=index_dir)

def build_index_ui(data_root: str, index_dir: str) -> None:
    if st.button("Построить / обновить индекс", type="primary", use_container_width=True):
        with st.spinner("Индексирую PDF-архив... это может занять несколько минут"):
            ingestor = NTIIngestor(data_root=data_root, index_dir=index_dir)
            stats = ingestor.build()
            st.session_state.index_ready = True
        st.success(
            f"Готово: {stats.pdf_files} PDF, {stats.page_docs} страниц-документов, {stats.chunks} чанков."
        )


def show_index_stats(index_dir: str) -> None:
    stats_path = Path(index_dir) / "stats.json"
    if not stats_path.exists():
        st.info("Индекс пока не создан.")
        return
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    col1, col2, col3 = st.columns(3)
    col1.metric("PDF", stats.get("pdf_files", 0))
    col2.metric("Страницы", stats.get("page_docs", 0))
    col3.metric("Чанки", stats.get("chunks", 0))


def generate_questions_ui(index_dir: str, topic: str, difficulty: str, num_questions: int) -> None:
    if st.button("Сгенерировать задания", use_container_width=True):
        stats_path = Path(index_dir) / "stats.json"
        if not stats_path.exists():
            st.error("Сначала постройте индекс.")
            return

        with st.spinner("Агенты читают контекст, пишут задание и валидируют его..."):
            try:
                rag = get_rag(index_dir)
                generator = MultiAgentExamGenerator(rag)
                items = generator.generate_many(
                    topic=topic,
                    difficulty=difficulty,
                    num_questions=num_questions,
                )
                st.session_state.generated_items = items

                if not items:
                    st.warning("Не удалось сгенерировать ни одного валидного задания.")
            except Exception as e:
                st.session_state.generated_items = []
                st.error(f"Ошибка генерации: {e}")
                st.exception(e)


def render_generated_items() -> None:
    items = st.session_state.get("generated_items", [])
    if not items:
        return

    st.subheader("Сгенерированные задания")
    export_rows = []

    for idx, item in enumerate(items, start=1):
        with st.container(border=True):
            st.markdown(f"### Задание {idx}")
            st.write(item.question)
            for option_idx, option in enumerate(item.options):
                prefix = "✅" if option_idx == item.correct_option_index else "▫️"
                st.write(f"{prefix} {chr(65 + option_idx)}. {option}")

            with st.expander("Пояснение и валидация", expanded=True):
                st.markdown(f"**Правильный ответ:** {item.correct_option_text}")
                st.markdown(f"**Пояснение:** {item.explanation}")
                st.json(item.critic_summary)

            with st.expander("Источники"):
                source_df = pd.DataFrame(item.sources)
                st.dataframe(source_df, use_container_width=True)

            export_rows.append(
                {
                    "question": item.question,
                    "options": item.options,
                    "correct_option_index": item.correct_option_index,
                    "correct_option_text": item.correct_option_text,
                    "explanation": item.explanation,
                    "difficulty": item.difficulty,
                    "source_ids": item.source_ids,
                    "sources": item.sources,
                    "critic_summary": item.critic_summary,
                }
            )

    st.download_button(
        "Скачать JSON",
        data=json.dumps(export_rows, ensure_ascii=False, indent=2),
        file_name="nti_generated_tasks.json",
        mime="application/json",
        use_container_width=True,
    )


def retrieval_preview_ui(index_dir: str, query: str, difficulty: str) -> None:
    if not query.strip():
        return
    stats_path = Path(index_dir) / 'stats.json'
    if not stats_path.exists():
        return
    with st.expander("Предпросмотр retrieval"):
        rag = get_rag(index_dir)
        docs = rag.retrieve(query=query, difficulty=difficulty, k=5)
        for i, doc in enumerate(docs, start=1):
            meta = doc.metadata
            st.markdown(
                f"**{i}. {meta.get('source_path')}** | стр. {meta.get('page')} | "
                f"{meta.get('difficulty_ru')} | score={meta.get('hybrid_score')}"
            )
            st.caption(meta.get("raw_text", "")[:700] + "...")


init_state()

st.title("MVP: генерация и валидация тестовых заданий по материалам НТИ")
st.caption("RAG + hybrid retrieval + multi-agent validation")

with st.sidebar:
    st.header("Настройки")
    data_root = st.text_input("Каталог с PDF", value="./data/nti")
    index_dir = st.text_input("Каталог индекса", value="./storage/index")
    difficulty = st.selectbox(
        "Целевой уровень",
        options=list(DIFFICULTY_LABELS.keys()),
        format_func=lambda x: DIFFICULTY_LABELS[x],
    )
    num_questions = st.slider("Количество заданий", min_value=1, max_value=10, value=3)
    build_index_ui(data_root=data_root, index_dir=index_dir)
    st.markdown("---")
    show_index_stats(index_dir=index_dir)

col_left, col_right = st.columns([1.4, 1])
with col_left:
    topic = st.text_area(
        "Запрос / тема",
        value="Сгенерируй задания по теме: архитектура неба, автономность дронов и технологические волны НТИ.",
        height=130,
    )
    generate_questions_ui(index_dir=index_dir, topic=topic, difficulty=difficulty, num_questions=num_questions)
    render_generated_items()

with col_right:
    st.subheader("Диагностика")
    retrieval_preview_ui(index_dir=index_dir, query=topic, difficulty=difficulty)

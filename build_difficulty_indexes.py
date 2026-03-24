from pathlib import Path
from rag_engine import create_embeddings
from ingestion import load_index_documents
from langchain_community.vectorstores import FAISS

INDEX_DIR = Path("./storage/index")
OUTPUT_DIR = Path("./storage")

docs = load_index_documents(INDEX_DIR)
embeddings = create_embeddings()

by_diff = {
    "beginner": [],
    "advanced": [],
    "expert": [],
}

for doc in docs:
    diff = doc.metadata.get("difficulty_code")
    if diff in by_diff:
        by_diff[diff].append(doc)

for diff, subset in by_diff.items():
    if not subset:
        continue

    print(f"Строим индекс для {diff}: {len(subset)} документов")

    vs = FAISS.from_documents(subset, embeddings)

    save_path = OUTPUT_DIR / f"index_{diff}"
    vs.save_local(str(save_path))

    print(f"Сохранено в {save_path}")
    
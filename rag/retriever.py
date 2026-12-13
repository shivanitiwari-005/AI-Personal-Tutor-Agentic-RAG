from pathlib import Path
import pickle
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data/study_materials")
INDEX_DIR = Path("data/index")
INDEX_FILE = INDEX_DIR / "faiss.index"
TEXT_FILE = INDEX_DIR / "chunks.pkl"

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _model

def load_pdfs():
    documents = []
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for pdf in DATA_DIR.glob("*.pdf"):
        reader = PdfReader(str(pdf))
        for page_no, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            if text.strip():
                documents.append({
                    "source": pdf.name,
                    "page": page_no,
                    "text": text
                })
    return documents

def chunk_text(text, chunk_size=900, overlap=150):
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks

def build_or_load_index(force_rebuild=False):
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    if INDEX_FILE.exists() and TEXT_FILE.exists() and not force_rebuild:
        return

    docs = load_pdfs()
    chunks = []
    for doc in docs:
        for chunk in chunk_text(doc["text"]):
            chunks.append(
                f"Source: {doc['source']} | Page: {doc['page']}\n{chunk}"
            )

    if not chunks:
        return

    embeddings = get_model().encode(chunks, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype="float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_FILE))
    with open(TEXT_FILE, "wb") as f:
        pickle.dump(chunks, f)

def search(query, top_k=5):
    build_or_load_index()
    if not INDEX_FILE.exists() or not TEXT_FILE.exists():
        return []

    index = faiss.read_index(str(INDEX_FILE))
    with open(TEXT_FILE, "rb") as f:
        chunks = pickle.load(f)

    q = get_model().encode([query], normalize_embeddings=True)
    q = np.asarray(q, dtype="float32")
    scores, ids = index.search(q, min(top_k, len(chunks)))

    return [chunks[i] for i in ids[0] if i >= 0]

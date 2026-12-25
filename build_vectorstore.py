"""Create a local FAISS index and keep the source of each passage."""
from pathlib import Path
import json

import faiss
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


def build(encoder):
    chunks = []
    for path in sorted((ROOT / "documents").glob("*.txt")):
        words = path.read_text(encoding="utf-8").split()
        for i in range(0, len(words), 65):
            chunks.append({"source": path.name, "text": " ".join(words[i:i+80])})
            if i + 80 >= len(words):
                break
    if not chunks:
        raise ValueError("Add UTF-8 text files to documents/ first.")
    vectors = encoder.encode([c["text"] for c in chunks], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    (ROOT / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    faiss.write_index(index, str(ROOT / "documents.faiss"))
    return index, chunks


if __name__ == "__main__":
    _, chunks = build(SentenceTransformer(ENCODER))
    print(f"Indexed {len(chunks)} passages.")

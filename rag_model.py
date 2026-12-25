import json
from functools import lru_cache

import faiss
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from build_vectorstore import ENCODER, ROOT, build


@lru_cache(maxsize=1)
def resources():
    encoder = SentenceTransformer(ENCODER)
    path, meta = ROOT / "documents.faiss", ROOT / "chunks.json"
    if path.exists() and meta.exists():
        index = faiss.read_index(str(path))
        chunks = json.loads(meta.read_text(encoding="utf-8"))
        if index.ntotal != len(chunks):
            raise ValueError("Rebuild the index with python build_vectorstore.py")
    else:
        index, chunks = build(encoder)
    model = pipeline("text2text-generation", model="valhalla/t5-base-qa-qg-hl")
    return encoder, index, chunks, model


def answer(query):
    encoder, index, chunks, model = resources()
    vector = encoder.encode([query], normalize_embeddings=True)
    _, ids = index.search(vector, min(3, index.ntotal))
    passages = [chunks[i] for i in ids[0]]
    context = " ".join(p["text"] for p in passages)
    output = model(f"question: {query} context: {context}", max_new_tokens=80,
                   truncation=True, do_sample=False)
    return output[0]["generated_text"], passages

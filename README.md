# Product knowledge assistant

Search five bundled product documents from a Streamlit interface. A rule-based router handles arithmetic and glossary requests locally. Product questions, including model numbers like RTX 4070, use retrieval and T5.

## Quick start

Use Python 3.11. Model weights download on first use.

```bash
git clone https://github.com/Nishant2102/RAG-Based-Assistant-Platform.git
cd RAG-Based-Assistant-Platform
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest
python build_vectorstore.py
streamlit run app.py
```

## How it works

- The indexer splits UTF-8 files under documents/ into overlapping passages. MiniLM produces normalized embeddings for a FAISS inner-product index.
- Document queries retrieve up to three passages. A T5 question-answering model generates a short answer. Check the displayed passages before relying on it. Some context may be truncated.
- The calculator accepts short arithmetic expressions. The offline glossary covers seven technical terms. Both tools and their tests can run without downloading model weights.

| Example | Expected behavior |
| --- | --- |
| How much memory does the RTX 4070 have? | Retrieve product documentation |
| Define GPU | Show the glossary definition |
| Calculate 2 * (5 - 3) | Return 4 |

Run `python build_vectorstore.py` again after editing documents and restart Streamlit. Keep generated index files local. The tests cover routing and tool logic, not answer quality.

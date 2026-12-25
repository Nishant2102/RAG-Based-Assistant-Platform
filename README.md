# RAG assistant

“How much memory does the RTX 4070 have?” used to send `4070` to the calculator. That's why there's a [test for model numbers](test_routing.py).

The app searches five [product documents](documents/) and shows the passages it used below each answer. MiniLM embeds the question, FAISS finds the three closest passages and T5 generates a short answer. A passage can get cut off, so check the source when you need an exact spec.

## Run it locally

Use Python 3.11. The first run downloads the models.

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

After changing a text file in `documents/`, rerun `python build_vectorstore.py` and restart Streamlit.

## Other queries

Try `define GPU` for the small offline glossary or `calculate 2 * (5 - 3)` for arithmetic. These two tools work without loading the language model. The unit tests check which tool gets picked and what the local tools return. They don't measure T5's answer quality.

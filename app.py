import streamlit as st
from routing import define_term, route_query, use_calculator

st.set_page_config(page_title="Product knowledge assistant")
st.title("Product knowledge assistant")
st.caption("Try “How much memory does the RTX 4070 have?”, “define GPU” or “6 * (8 + 2)”.")
query = st.text_input("Question", max_chars=300).strip()
if query:
    route = route_query(query)
    if route == "calculator":
        st.write(use_calculator(query))
    elif route == "dictionary":
        st.write(define_term(query))
    else:
        from rag_model import answer
        st.caption("Product number lookup" if route == "number_theory" else "Document search")
        with st.spinner("Searching the product documents…"):
            result, docs = answer(query)
        st.write(result)
        st.subheader("Check the supporting passages")
        for doc in docs:
            st.markdown("**" + doc["source"] + "**")
            st.text(doc["text"])

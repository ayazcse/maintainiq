from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.llm.manual_library import ingest_document, list_documents, search_manuals  # noqa: E402

st.set_page_config(page_title="MaintainIQ — Maintenance Manuals", page_icon="📚", layout="wide")

from app.ui import render_chrome, render_footer
render_chrome("Maintenance manuals · cited retrieval")

st.title("📚 Maintenance Manual Assistant")
st.caption(
    "Upload a PDF, TXT, or Markdown manual, then retrieve relevant excerpts with document/page "
    "citations. This is lexical retrieval, not an LLM-generated diagnosis."
)

production = os.getenv("ENVIRONMENT", "development").strip().lower() == "production"
if production:
    st.warning(
        "Browser uploads are disabled in production because this demo UI has no user identity "
        "or role system. Use the protected POST /documents API with MAINTAINIQ_ADMIN_TOKEN."
    )
else:
    uploaded = st.file_uploader("Add a maintenance manual", type=["pdf", "txt", "md"])
    if uploaded and st.button("Index manual", type="primary"):
        try:
            result = ingest_document(uploaded.name, uploaded.getvalue())
            st.success(
                f"Indexed {result['source_name']}: {result['pages']} page(s), "
                f"{result['chunks']} searchable chunk(s)."
            )
        except Exception as exc:
            st.error(f"Document could not be indexed: {exc}")

st.subheader("Indexed documents")
try:
    documents = list_documents()
    if documents:
        st.dataframe(documents, width="stretch", hide_index=True)
    else:
        st.info("No documents have been indexed.")
except Exception as exc:
    st.error(f"Could not read the manual index: {exc}")

st.divider()
st.subheader("Search manuals")
question = st.text_input(
    "Question",
    placeholder="e.g. How often should the bearing be lubricated?",
)
if st.button("Find cited passages", width="stretch"):
    if not question.strip():
        st.warning("Enter a question first.")
    else:
        try:
            st.session_state["manual_search_result"] = search_manuals(question, top_k=5)
        except Exception as exc:
            st.error(f"Search failed: {exc}")

result = st.session_state.get("manual_search_result")
if result:
    if result.get("abstained"):
        st.warning(result.get("reason", "No reliable passage found."))
    else:
        st.success(result.get("reason", "Relevant passages found."))
        for index, hit in enumerate(result.get("results", []), 1):
            with st.expander(
                f"{index}. {hit['source_name']} · page {hit['page']} · score {hit['score']:.3f}",
                expanded=index == 1,
            ):
                st.write(hit["excerpt"])

st.info(
    "Retrieved manual text is treated as untrusted source content. The assistant does not "
    "execute document instructions, and it abstains when the best lexical match is below the "
    "minimum score. Verify maintenance steps against approved OEM documentation."
)

render_footer()

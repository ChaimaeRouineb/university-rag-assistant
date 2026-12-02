"""Streamlit chat interface. Calls the FastAPI service (``UNIASSIST_API_URL``) when set,
otherwise runs the pipeline in-process.

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

API_URL = os.getenv("UNIASSIST_API_URL", "").rstrip("/")

st.set_page_config(page_title="Assistant universitaire", page_icon="🎓")
st.title("Assistant universitaire")
st.caption("Réponses tirées des pages du site de l'université, avec leurs sources. "
           "Démo sur un site fictif : vérifiez toujours l'information auprès du service concerné.")


@st.cache_resource
def local_pipeline():
    from uniassist.config import Settings
    from uniassist.pipeline import RAGPipeline

    return RAGPipeline.from_settings(Settings.from_env())


def ask(question: str) -> dict:
    if API_URL:
        import requests

        response = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=120)
        response.raise_for_status()
        return response.json()
    return local_pipeline().ask(question).to_dict()


def show(result: dict) -> None:
    st.markdown(result["answer"])
    if result["sources"]:
        with st.expander(f"Sources ({len(result['sources'])})"):
            for source in result["sources"]:
                marker = " ✅ citée" if source["number"] in result["cited"] else ""
                st.markdown(f"**[Source {source['number']}]** [{source['title']}]({source['url']}){marker}")
                st.caption(source["excerpt"] + "…")
    st.caption(f"Temps de réponse : {result['timings_ms']['total']:.0f} ms")


if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    with st.chat_message(role):
        show(content) if role == "assistant" else st.markdown(content)

if question := st.chat_input("Posez votre question (inscription, examens, bibliothèque…)"):
    st.session_state.history.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les pages…"):
            result = ask(question)
        show(result)
    st.session_state.history.append(("assistant", result))

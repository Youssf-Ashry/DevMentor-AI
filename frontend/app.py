import os
import requests
import streamlit as st

st.set_page_config(page_title="DevMentor AI", page_icon="💻", layout="centered")
API = os.getenv("DEVMENTOR_API", "http://127.0.0.1:8000")
st.title("DevMentor AI")
st.caption("Ask a software engineering question and explore the source behind each answer.")

with st.sidebar:
    st.header("Knowledge base")
    st.markdown("- Software development lifecycle\n- Requirements & architecture\n- Testing & quality\n- Git & delivery")
    try:
        health = requests.get(f"{API}/health", timeout=3).json()
        if health.get("index_ready"):
            st.success("Knowledge index ready")
            st.caption(f"Model: {health.get('model_mode', 'base')}")
        else:
            st.warning("Build the knowledge index first.")
    except (requests.RequestException, ValueError):
        st.error("Backend is offline")
    if st.button("New conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption("Answers are generated from the indexed learning notes. Verify important details in the cited passage.")

if "messages" not in st.session_state:
    st.session_state.messages = []

def show_message(message):
    with st.chat_message(message["role"]):
        if message.get("topic"):
            st.caption(message["topic"])
        st.markdown(message["content"])
        for source in message.get("sources", []):
            with st.expander(f"[{source['id']}] {source['source']} · page {source['page']}"):
                st.write(source["text"])
                st.caption(f"Retrieval similarity: {source['score']:.2f}")

for message in st.session_state.messages:
    show_message(message)

suggestion = None
if not st.session_state.messages:
    st.subheader("Try asking")
    for sample in ["What is the difference between Agile and Waterfall?", "How do unit and integration testing differ?", "What is a Git merge conflict?"]:
        if st.button(sample, use_container_width=True):
            suggestion = sample

question = st.chat_input("Ask about software engineering…", max_chars=1000) or suggestion
if question:
    user = {"role": "user", "content": question}
    st.session_state.messages.append(user)
    show_message(user)
    with st.spinner("Retrieving references and generating an answer locally…"):
        try:
            response = requests.post(f"{API}/query", json={"question": question}, timeout=300)
            response.raise_for_status()
            result = response.json()
            reply = {"role": "assistant", "content": result["answer"], "sources": result["sources"], "topic": result.get("topic")}
        except (requests.RequestException, ValueError, KeyError):
            reply = {"role": "assistant", "content": "I couldn't complete the request. Check that the backend and model are ready, then try again."}
    st.session_state.messages.append(reply)
    show_message(reply)

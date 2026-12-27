import os
import requests
import streamlit as st

st.set_page_config(page_title="DevMentor AI", page_icon="💻", layout="centered")
API = os.getenv("DEVMENTOR_API", "http://127.0.0.1:8000")
CLOUD_MODEL = os.getenv("DEVMENTOR_CLOUD_MODEL")
MODEL_LABELS = {"base": "Base Model + RAG", "finetuned": "Fine-tuned Model + RAG"}
st.title("DevMentor AI")
st.caption("Ask a software engineering question and explore the source behind each answer.")

with st.sidebar:
    st.header("Knowledge base")
    st.markdown("- Software development lifecycle\n- Requirements & architecture\n- Testing & quality\n- Git & delivery\n- Feature flags & progressive delivery")
    health = {}
    try:
        health = requests.get(f"{API}/health", timeout=20 if CLOUD_MODEL else 3).json()
        if health.get("index_ready"):
            st.success("Knowledge index ready")
        else:
            st.warning("Build the knowledge index first.")
    except (requests.RequestException, ValueError):
        st.error("Backend is offline")
    selected_label = st.radio("Model", list(MODEL_LABELS.values()), index=0 if health.get('adapter_available') is False else 1, key="selected_model")
    selected_mode = next(mode for mode, label in MODEL_LABELS.items() if label == selected_label)
    st.caption(f"Model: {CLOUD_MODEL} ({selected_mode})" if CLOUD_MODEL else f"Model: {selected_mode}")
    if selected_mode == 'finetuned' and health.get('adapter_available') is False:
        st.warning('Check the cloud GPU runtime and adapter.' if CLOUD_MODEL else 'Fine-tuned adapter is missing. Run Install-Adapter.bat.')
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
        if message.get("model_mode"):
            st.caption(MODEL_LABELS[message["model_mode"]])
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
            response = requests.post(f"{API}/query", json={"question": question, "model_mode": selected_mode}, timeout=300)
            response.raise_for_status()
            result = response.json()
            reply = {"role": "assistant", "content": result["answer"], "sources": result["sources"], "topic": result.get("topic"), "model_mode": result.get("model_mode", selected_mode)}
        except (requests.RequestException, ValueError, KeyError):
            reply = {"role": "assistant", "content": "I couldn't complete the request. Check that the backend and model are ready, then try again."}
    st.session_state.messages.append(reply)
    show_message(reply)

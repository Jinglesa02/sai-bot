"""Streamlit web chat interface for Sai Bot."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
import streamlit as st

from sai_bot import MASTER_PROMPT, build_llm, trim_history


st.set_page_config(page_title="Sai Bot", page_icon="💬", layout="centered")
st.title("💬 Sai Bot")
st.caption("Conversational AI assistant powered by LangChain & Groq")


@st.cache_resource
def get_llm(api_key: str, model_name: str):
    """Initialize and cache the LangChain LLM client for a key/model pair."""
    return build_llm()


if "history" not in st.session_state:
    st.session_state.history = [SystemMessage(content=MASTER_PROMPT)]

with st.sidebar:
    st.subheader("Controls")
    if st.button("New Chat", use_container_width=True):
        st.session_state.history = [SystemMessage(content=MASTER_PROMPT)]
        st.rerun()
    st.markdown("---")
    st.caption("Powered by Groq (`ChatOpenAI`) with rolling memory.")

# Render existing conversation messages (skip the SystemMessage).
if len(st.session_state.history) == 1:
    with st.chat_message("assistant"):
        st.write("Hi! I'm Sai Bot. How can I help you today?")
else:
    for msg in st.session_state.history[1:]:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.write(msg.content)

if prompt := st.chat_input("Ask Sai Bot anything..."):
    with st.chat_message("user"):
        st.write(prompt)

    pending_history = trim_history(
        [*st.session_state.history, HumanMessage(content=prompt)]
    )

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                import os
                from dotenv import load_dotenv

                load_dotenv()
                api_key = os.getenv("GROQ_API_KEY", "")
                model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
                llm = get_llm(api_key, model_name)
                response = llm.invoke(pending_history)
                reply = response.content
                st.write(reply)
                st.session_state.history = [
                    *pending_history,
                    AIMessage(content=reply),
                ]
            except ValueError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error(f"Could not reach the model: {exc}")

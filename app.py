"""Streamlit web chat interface for Sai Bot with text and natural voice."""

import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
import streamlit as st

from sai_bot import MASTER_PROMPT, build_llm, trim_history
from voice_utils import (
    DEFAULT_VOICE_LABEL,
    WOMAN_VOICES,
    synthesize_speech,
    transcribe_audio,
)


st.set_page_config(page_title="Sai Bot", page_icon="💬", layout="centered")
st.title("💬 Sai Bot")
st.caption("Conversational AI assistant with natural voice — powered by LangChain & Groq")


@st.cache_resource
def get_llm(api_key: str, model_name: str):
    """Initialize and cache the LangChain LLM client for a key/model pair."""
    return build_llm()


def get_api_config() -> tuple[str, str]:
    """Load Groq API key and model name from environment or .env."""
    load_dotenv()
    return os.getenv("GROQ_API_KEY", ""), os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


if "history" not in st.session_state:
    st.session_state.history = [SystemMessage(content=MASTER_PROMPT)]
if "audio_replies" not in st.session_state:
    st.session_state.audio_replies = {}
if "autoplay_index" not in st.session_state:
    st.session_state.autoplay_index = None

with st.sidebar:
    st.subheader("Controls")
    if st.button("New Chat", use_container_width=True):
        st.session_state.history = [SystemMessage(content=MASTER_PROMPT)]
        st.session_state.audio_replies = {}
        st.session_state.autoplay_index = None
        st.rerun()

    st.markdown("---")
    st.subheader("Voice Settings")
    voice_mode = st.radio(
        "Reply mode",
        options=[
            "Match input (voice → voice, text → text)",
            "Always speak replies",
            "Text only (mute voice)",
        ],
        index=0,
    )
    voice_enabled = voice_mode != "Text only (mute voice)"
    autoplay_voice = st.toggle("Auto-play voice reply", value=True, disabled=not voice_enabled)
    voice_label = st.selectbox(
        "Woman Voice",
        options=list(WOMAN_VOICES.keys()),
        index=list(WOMAN_VOICES.keys()).index(DEFAULT_VOICE_LABEL),
        disabled=not voice_enabled,
    )
    selected_voice_id = WOMAN_VOICES[voice_label]

    st.markdown("---")
    st.caption("Powered by Groq (`ChatOpenAI` + Whisper) and Neural Edge TTS.")


def generate_reply(user_text: str, from_voice: bool) -> None:
    """Run one conversational turn, save memory, and synthesize voice when enabled for the input."""
    api_key, model_name = get_api_config()
    pending_history = trim_history(
        [*st.session_state.history, HumanMessage(content=user_text)]
    )
    try:
        llm = get_llm(api_key, model_name)
        response = llm.invoke(pending_history)
    except ValueError as exc:
        st.warning(str(exc))
        return
    except Exception as exc:
        st.error(f"Could not reach the model: {exc}")
        return

    reply = response.content
    st.session_state.history = [*pending_history, AIMessage(content=reply)]
    reply_index = len(st.session_state.history) - 1

    should_speak = (
        voice_mode == "Always speak replies"
        or (voice_mode == "Match input (voice → voice, text → text)" and from_voice)
    )
    if should_speak:
        try:
            audio_bytes = synthesize_speech(reply, voice_id=selected_voice_id)
            if audio_bytes:
                st.session_state.audio_replies[reply_index] = audio_bytes
                if autoplay_voice:
                    st.session_state.autoplay_index = reply_index
        except Exception:
            pass


# Render existing conversation messages (skip the SystemMessage).
if len(st.session_state.history) == 1:
    with st.chat_message("assistant"):
        st.write(
            "Hi! I'm Sai Bot. Type a message for a text reply, or tap the microphone next to Send for a voice reply."
        )
else:
    for idx, msg in enumerate(st.session_state.history[1:], start=1):
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.write(msg.content)
            if role == "assistant" and idx in st.session_state.audio_replies:
                should_autoplay = idx == st.session_state.autoplay_index
                st.audio(
                    st.session_state.audio_replies[idx],
                    format="audio/mp3",
                    autoplay=should_autoplay,
                )
                if should_autoplay:
                    st.session_state.autoplay_index = None

# Chat input with integrated microphone button right next to Send
submission = st.chat_input(
    "Ask Sai Bot anything...",
    accept_audio=True,
    audio_sample_rate=16000,
)

if submission:
    typed_text = (submission.text or "").strip() if hasattr(submission, "text") else str(submission).strip()
    recorded_audio = getattr(submission, "audio", None)
    spoken_text = ""

    if recorded_audio is not None:
        raw_bytes = recorded_audio.getvalue()
        if raw_bytes:
            api_key, _ = get_api_config()
            if not api_key:
                st.warning("GROQ_API_KEY is not set. Add it to your .env file or environment variables.")
            else:
                with st.spinner("Transcribing your voice..."):
                    try:
                        spoken_text = transcribe_audio(raw_bytes, api_key=api_key)
                    except Exception as exc:
                        st.error(f"Could not transcribe audio: {exc}")

    combined_prompt = "\n".join(part for part in (typed_text, spoken_text) if part).strip()
    if combined_prompt:
        with st.spinner("Thinking..."):
            generate_reply(combined_prompt, from_voice=bool(spoken_text))
        st.rerun()
    elif recorded_audio is not None:
        st.info("I couldn't hear any speech in that recording. Please try speaking again.")

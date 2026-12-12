"""Voice input (Groq Whisper STT) and natural woman voice output (Edge TTS)."""

import asyncio
import io
import re

import edge_tts
from openai import OpenAI

WOMAN_VOICES: dict[str, str] = {
    "Ava (Warm & Natural)": "en-US-AvaNeural",
    "Jenny (Conversational)": "en-US-JennyNeural",
    "Emma (Friendly)": "en-US-EmmaNeural",
    "Neerja (Indian English)": "en-IN-NeerjaNeural",
}

DEFAULT_VOICE_LABEL = "Ava (Warm & Natural)"


def clean_text_for_speech(text: str) -> str:
    """Strip markdown formatting so spoken replies sound natural."""
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    cleaned = re.sub(r"`{1,3}[^`]*`{1,3}", "", cleaned)
    cleaned = re.sub(r"[*_~#>]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def transcribe_audio(audio_bytes: bytes, api_key: str, filename: str = "speech.wav") -> str:
    """Transcribe browser microphone audio using Groq's free Whisper endpoint."""
    client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = filename
    transcript = client.audio.transcriptions.create(
        model="whisper-large-v3-turbo",
        file=audio_file,
    )
    return (transcript.text or "").strip()


async def _generate_edge_tts_async(text: str, voice_id: str) -> bytes:
    communicate = edge_tts.Communicate(text=text, voice=voice_id)
    audio_buffer = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_buffer.extend(chunk["data"])
    return bytes(audio_buffer)


def synthesize_speech(text: str, voice_id: str = WOMAN_VOICES[DEFAULT_VOICE_LABEL]) -> bytes:
    """Convert reply text into MP3 speech bytes using a natural neural woman voice."""
    spoken_text = clean_text_for_speech(text)
    if not spoken_text:
        return b""

    try:
        return asyncio.run(_generate_edge_tts_async(spoken_text, voice_id))
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(_generate_edge_tts_async(spoken_text, voice_id))
        finally:
            loop.close()

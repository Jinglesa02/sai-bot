# Sai Bot (LangChain + Groq API)

A lightweight command-line chatbot built with LangChain and Groq's free OpenAI-compatible API.

## Setup

1. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Get a free API key from [GroqCloud Console](https://console.groq.com/keys) and configure `.env`:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set `GROQ_API_KEY` to your `gsk_...` key. You can also change `GROQ_MODEL` (for example `openai/gpt-oss-20b` or `openai/gpt-oss-120b`).

## Run

```bash
python sai_bot.py
```

Type `quit` or `exit` to end the conversation.

# Sai Bot (LangChain + Groq API)

A real-time, continuous-loop conversational AI chatbot built with LangChain, Groq's OpenAI-compatible API, and a Streamlit web interface.

- **Live Demo (Render):** [https://sai-bot-1.onrender.com](https://sai-bot-1.onrender.com)

## Quick Start (Local Browser UI)

1. **Double-click to launch (macOS):** Double-click `Start_Sai.command` in the project folder to open Terminal and launch the Streamlit chat UI in your browser.
2. **Or run from Terminal:**
   ```bash
   cd ~/Desktop/sai-bot
   .venv/bin/python start_sai.py
   ```
   *(For CLI-only chat, run `.venv/bin/python sai_bot.py` and type `quit` or `exit` to stop.)*

## Manual Setup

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
   Edit `.env` and set `GROQ_API_KEY` to your `gsk_...` key. You can also set `GROQ_MODEL` (for example `openai/gpt-oss-20b` or `openai/gpt-oss-120b`).

## Deploy on Render

This repo includes `render.yaml` and `.streamlit/config.toml` for Render hosting:
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
- **Environment Variables:** Set `GROQ_API_KEY` (required) and `GROQ_MODEL` (optional, defaults to `openai/gpt-oss-20b`).

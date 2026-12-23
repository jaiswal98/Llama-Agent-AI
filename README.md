# Llama-Agent-AI
A web-based AI chatbot designed to answer trading and financial market queries in real-time. Built using FastAPI, Llama 3.2 / Mistral 7B (via Ollama), and a responsive frontend, this project simulates a trading assistant that educates users on swing trading strategies, technical indicators, market analysis, and risk management.

**Features**

Trading-Focused AI: Provides structured, educational responses about stocks, crypto, forex, and trading strategies.

Agent Memory: Remembers recent conversation history for contextual responses.

Floating Chatbot UI: Clickable chatbot icon opens a responsive chat window, similar to ChatGPT.

Responsive Design: Works seamlessly on desktop, tablet, and mobile devices.

Markdown Support: Preserves formatting in AI responses (bullet points, bold text, code examples).

Open-Source & Local: Runs locally using Ollama LLM, ensuring privacy and offline usage.

Market Prices: When a question names a symbol, the reply shows its last daily close with the date, moving averages (SMA 20/50/200, EMA 20) and RSI 14. The model gets the same figures.

**Tech Stack**

Backend: FastAPI, Pydantic, Requests

AI Model: Llama 3.2 1B / Mistral 7B via Ollama

Frontend: HTML, CSS, JavaScript (floating chat UI)

Templates & Static Files: Jinja2, custom CSS/JS

**How It Works**

User clicks the floating chat icon to open the chat window.

Messages are sent to the FastAPI backend.

The AI generates trading-focused responses using the local LLM.

Responses are displayed in the chat window with proper formatting.

Recent chat history is stored for contextual follow-ups.

**Ideal For**

Trading enthusiasts and learners

Educational platforms for stock/crypto strategies

Developers experimenting with LLM-powered chatbots

**Market Data**

Name a symbol in your question. Type tickers in capitals, or put `$` in front.

- NSE India: `TCS`, `BAJAJ-AUTO`
- BSE India: `TCS.BO`
- US: `AAPL.US`
- Indices, crypto and forex: `^NSEI`, `BTC-USD`, `EURUSD=X`, or a common name such as nifty or bitcoin

Prices are daily closes from Yahoo Finance, not live quotes. They need no key, but Yahoo doesn't officially support this endpoint and it can stop working without notice.

Two environment variables change the defaults:

- `DEFAULT_SYMBOL_SUFFIX` is added to plain tickers. The default is `.NS`, which means NSE India. Set it to an empty value for US stocks.
- `PRICE_SOURCE` picks the data source. Only `yahoo` exists so far. To add another, write a class in `market_data.py` and list it in `PRICE_SOURCES`.

**Run and Test**

```
pip install -r requirements.txt
ollama pull llama3.2:1b
uvicorn run_app_old:app --reload
```

```
pip install -r requirements-dev.txt
python -m pytest
```

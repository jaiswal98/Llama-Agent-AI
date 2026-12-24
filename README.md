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

**Setup**

You need Python 3.11 or newer and [Ollama](https://ollama.com).

```
pip install -r requirements.txt
ollama pull llama3.2:1b
uvicorn run_app_new:app
```

To run the version without documents, use `run_app_old:app` instead.

Then open http://localhost:8000. Ollama must be running for the chatbot to reply. Once you have added documents, the first start downloads a small embedding model (`all-MiniLM-L6-v2`), so it needs an internet connection.

**Adding Documents**

Put your documents in the `data/` folder as UTF-8 `.txt` or `.md` files, directly in the folder and not in subfolders. Other file types are skipped with a warning.

Restart the app after you add, edit or remove a document. It rebuilds its index when the documents have changed.

If `data/` is missing or empty, the app still starts. It logs a warning and answers without documents.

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

**Backtesting Nifty Option Spreads**

The `backtest` package tests one set of rules on NSE's free end-of-day option prices. It places no orders and connects to no broker.

```
python -m backtest download
python -m backtest run
python -m backtest compare
python -m backtest published
```

The first download covers 2015 to today. It takes about half an hour and is kept in `market_cache/` (set `NSE_CACHE_DIR` to move it). Later downloads fetch only new days.

The rules buy a Nifty option near the current level and sell one about 0.8% further away, so the most a trade can lose is the price paid plus costs. They bet on a rise when Nifty is above its 50-day average and on a fall when it is below. They use the first monthly expiry at least 25 days away, and close 7 days before it or when the trend changes. A decision made on one day's close is traded at the next day's close.

`compare` judges a second set of 16 rule versions, on 2015 to 2021 only, against a pass mark written in `backtest/rules.py` before they were run. `published` does the same for 6 versions of methods that well-known traders have written about, with the loss capped. As of December 2026, none of the 31 versions tried has passed. If you add more, raise the bar for luck to match, because trying more rules makes a lucky result more likely.

- Results from 2022 onwards are hidden unless you add `--final-check`. Change the rules only by looking at the earlier years, or the check stops meaning anything.
- `--trades FILE` writes every trade to a CSV file.
- Every trade is sized like one lot today (65 x 200 points) and pays Groww's charges as of December 2026.
- Slippage is an assumption: 0.3% of each option's price. The report also shows 1%.
- The daily files hold each option's last trade, which may be hours old for options far from Nifty's level. The backtest uses the better traded of the matching call and put spreads to avoid false profits.

**Backtesting Large Stocks**

```
python -m backtest download-stocks
python -m backtest stocks
```

This tests 12 versions of six rules that hold large NSE stocks for weeks or months. Each month the stock list is rebuilt from the 50 most traded shares of the previous half year, so companies that later failed are included. The rules and pass mark are in `backtest/stock_rules.py`.

One version passed on 2015 to 2021: holding the 10 stocks whose prices moved least over the past year. Its one final check, `--final-check` on 2022 to 23 December 2026, gave 8.9% a year against 7.7% for Nifty. That lead is small enough to be luck. The final check is now used up, so later changes to the rule can't be proven on those years.

- Trades happen at the next day's opening price, with Groww's delivery charges and 0.1% slippage.
- Dividends are left out of both the stocks and Nifty. Income tax and Groww's API fee are not included.
- An opening price more than 22% below the last close is read as a split or bonus issue. Two demergers are listed by hand in `stock_engine.py`.

**Same-Day Trades**

`python -m backtest intraday` tests 18 versions of rules that buy or short a large stock and close it the same day. It needs the files from `download-stocks`, and fetches hourly prices from Yahoo. None passed on the first years (2015 to 2021, or 2024 to 2025 for hourly prices). The later years haven't been looked at.

**Paper Trading**

`.github/workflows/paper-trading.yml` runs the calmest-stocks rule every trading day with Rs 100,000 of pretend money. It runs on GitHub, so your computer can be off. It places no real orders and uses no broker login.

- Each evening it writes down the orders for the next trading day, before that day's prices exist. The next evening it fills them at the real opening price and checks that they match.
- The report is the `README.md` on the `paper-trading` branch, with every order in `orders.csv` and each day's value in `daily.csv`. That branch is created on the first run.
- It stops placing orders after a loss of Rs 22,500.
- If something goes wrong, the run fails and the report lists the problem. GitHub can email you about failed runs, depending on your notification settings.

To try it on your computer, run `python -m backtest paper`. That keeps a separate account in `market_cache/paper`.

**Test**

```
pip install -r requirements-dev.txt
python -m pytest
```

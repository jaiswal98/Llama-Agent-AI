import importlib
import json
import sys
import types
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from market_data import PriceDataError, PriceHistory, SymbolNotFound


class FakePrices:
    name = "Test Source"

    def daily_history(self, symbol):
        if symbol == "NOPE.NS":
            raise SymbolNotFound(symbol)
        if symbol == "DOWN.NS":
            raise PriceDataError("timed out")
        dates = [date(2026, 12, 22) - timedelta(days=i) for i in range(249, -1, -1)]
        return PriceHistory(symbol, "INR", dates, [float(n) for n in range(1, 251)])


@pytest.fixture(params=["run_app_old", "run_app_new"])
def chat(request, monkeypatch):
    # run_app_new cannot import its knowledge base yet, so a stub stands in.
    helper = types.ModuleType("rag_helper")
    helper.TradingKnowledgeBase = lambda: types.SimpleNamespace(retrieve_context=lambda q: "")
    monkeypatch.setitem(sys.modules, "rag_helper", helper)

    app = importlib.import_module(request.param)
    monkeypatch.setattr(app, "chat_history", [])
    monkeypatch.setattr(app, "price_source", FakePrices())
    prompts = []

    def fake_ollama(url, json, stream):
        prompts.append(json["prompt"])
        return types.SimpleNamespace(iter_lines=lambda: [_line("Model "), _line("answer")])

    monkeypatch.setattr(app.requests, "post", fake_ollama)
    client = TestClient(app.app)

    def ask(text):
        body = {"messages": [{"role": "user", "content": text}]}
        reply = client.post("/v1/chat/completions", json=body).json()
        return reply["choices"][0]["message"]["content"], prompts[-1]

    return ask


def _line(text):
    return json.dumps({"response": text}).encode()


def test_symbol_question_uses_fetched_prices(chat):
    reply, prompt = chat("How is TCS doing?")
    data = (
        "TCS.NS: last daily close 250.00 INR on 2026-12-22 (Test Source). "
        "SMA20 240.50, SMA50 225.50, SMA200 150.50, EMA20 240.50, RSI14 100.0."
    )
    assert reply == f"{data}\n\nModel answer"
    assert data in prompt
    assert prompt.endswith("user: How is TCS doing?\nassistant:")


def test_question_without_symbol_is_unchanged(chat):
    reply, prompt = chat("What is swing trading?")
    assert reply == "Model answer"
    assert "Market data" not in prompt


def test_missing_prices_are_reported(chat):
    reply, prompt = chat("Compare NOPE and DOWN")
    assert "NOPE.NS: no daily prices found on Test Source. For a US stock, type NOPE.US." in reply
    assert "DOWN.NS: prices could not be fetched from Test Source." in reply
    assert "do not guess" in prompt


def test_earlier_messages_stay_in_the_prompt_once(chat):
    chat("How is TCS doing?")
    _, prompt = chat("What is swing trading?")
    assert prompt.count("user: How is TCS doing?") == 1
    assert prompt.count("user: What is swing trading?") == 1

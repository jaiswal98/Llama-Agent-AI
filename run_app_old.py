from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from chat_support import add_to_history, generate, get_history, get_session_id
from market_context import build_market_context
from market_data import get_price_source

app = FastAPI(title="Trading AI Assistant")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

price_source = get_price_source()


class ChatRequest(BaseModel):
    model: str = "llama3.2:1b" 
    messages: list


@app.get("/", response_class=HTMLResponse)
async def homepage(request: Request):
    page = templates.TemplateResponse("index.html", {"request": request})
    get_session_id(request, page)  # sets the cookie before the first message
    return page


@app.post("/v1/chat/completions")
async def chat_completion(request: ChatRequest, http_request: Request, response: Response):
    session_id = get_session_id(http_request, response)
    chat_history = get_history(session_id)

    system_prompt = (
        "You are a professional trading education assistant. "
        "You explain swing trading, indicators, price action, risk management, and stock analysis "
        "in a structured and easy-to-understand way. Avoid financial advice."
    )

    prompt = f"System: {system_prompt}\n"
    for msg in chat_history + request.messages[:-1]:
        prompt += f"{msg['role']}: {msg['content']}\n"

    question = request.messages[-1]
    market = build_market_context(question["content"], price_source)
    prompt += market.prompt
    prompt += f"{question['role']}: {question['content']}\n"
    prompt += "assistant:"

    output_text = market.add_to_reply(generate(request.model, prompt))

    add_to_history(
        session_id, request.messages + [{"role": "assistant", "content": output_text}]
    )

    return {
        "id": "chatcmpl-local",
        "object": "chat.completion",
        "model": request.model,
        "choices": [{"message": {"role": "assistant", "content": output_text}}],
    }

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from chat_support import add_to_history, generate, get_history, get_session_id
from market_context import build_market_context
from market_data import get_price_source
from rag_helper import TradingKnowledgeBase

app = FastAPI(title="AI Trading Chatbot with RAG")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Load FAISS
kb = TradingKnowledgeBase()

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

    # Get user message
    user_message = request.messages[-1]["content"]

    context = kb.retrieve_context(user_message)
    market = build_market_context(user_message, price_source)

    chat_history.append({"role": "user", "content": user_message})

    # System instruction
    system_prompt = (
        "You are a trading education assistant. Use the provided context to answer. "
        "DO NOT give financial advice. Explain concepts clearly."
    )

    # Final prompt
    prompt = (
        f"System: {system_prompt}\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Chat History:\n"
    )

    for msg in chat_history[:-1]:
        prompt += f"{msg['role']}: {msg['content']}\n"

    prompt += market.prompt
    prompt += f"user: {user_message}\n"

    prompt += "assistant:"

    # Send to Local Llama model
    output_text = market.add_to_reply(generate(request.model, prompt))

    # Saved only after a reply, so a failed question is not kept
    add_to_history(session_id, [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": output_text},
    ])

    # Final Answer
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": output_text
                }
            }
        ]
    }

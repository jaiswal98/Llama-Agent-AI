"""Per-session chat history and the Ollama call, shared by both apps."""
import json
import re
import uuid
from collections import OrderedDict

import requests
from fastapi import HTTPException, Request, Response

OLLAMA_URL = "http://localhost:11434/api/generate"
# Seconds to connect, then seconds to wait for each piece of the reply.
# The second is long because the first request also loads the model.
OLLAMA_TIMEOUT = (5, 300)

SESSION_COOKIE = "chat_session"
MAX_MESSAGES = 20
MAX_SESSIONS = 1000

# Session id -> messages, least recently used first. Lives in this process
# only: a restart clears it, and several workers would each have their own.
_histories = OrderedDict()


def get_session_id(request: Request, response: Response) -> str:
    """Return the browser's session id, setting the cookie if it has none."""
    session_id = request.cookies.get(SESSION_COOKIE, "")
    if not re.fullmatch(r"[0-9a-f]{32}", session_id):
        session_id = uuid.uuid4().hex
        response.set_cookie(
            SESSION_COOKIE,
            session_id,
            httponly=True,
            samesite="lax",
            secure=request.url.scheme == "https",
        )
    return session_id


def get_history(session_id: str) -> list:
    return list(_histories.get(session_id, []))


def add_to_history(session_id: str, messages: list) -> None:
    _histories[session_id] = (get_history(session_id) + messages)[-MAX_MESSAGES:]
    _histories.move_to_end(session_id)
    while len(_histories) > MAX_SESSIONS:
        _histories.popitem(last=False)


def generate(model: str, prompt: str) -> str:
    """Ask Ollama for a reply. Failures become an HTTP error the page can show."""
    try:
        with requests.post(
            OLLAMA_URL,
            json={"model": model, "prompt": prompt},
            stream=True,
            timeout=OLLAMA_TIMEOUT,
        ) as reply:
            if reply.status_code == 404:
                raise HTTPException(
                    503,
                    f"The model \"{model}\" isn't installed in Ollama. "
                    f"Run \"ollama pull {model}\", then try again.",
                )
            reply.raise_for_status()

            output_text = ""
            for line in reply.iter_lines():
                if line:
                    data = json.loads(line)
                    if "error" in data:
                        raise HTTPException(
                            502, f"The AI model reported an error: {data['error']}"
                        )
                    output_text += data.get("response", "")
            return output_text
    except requests.ConnectTimeout:
        raise HTTPException(503, "Can't reach the AI model. Check that Ollama is running, then try again.")
    except requests.Timeout:
        raise HTTPException(504, "The AI model took too long to reply. Please try again.")
    except requests.ConnectionError:
        raise HTTPException(503, "Can't reach the AI model. Check that Ollama is running, then try again.")
    except (requests.RequestException, ValueError):
        raise HTTPException(502, "The AI model returned an error. Please try again.")

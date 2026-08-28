"""
FastAPI version of the feedback-card demo.

Same round-trip as app.py (the Streamlit version):
  1. POST /chat with a user message -> agent runs a turn.
  2. If the agent called show_feedback_card, the endpoint returns that card
     payload in the JSON response.
  3. The custom frontend renders the card and, on submit, POSTs the answer
     back to /chat as an ordinary new user turn prefixed "[Feedback submitted]".
     No LongRunningFunctionTool, no function_call_id plumbing.

Run:
    export ANTHROPIC_API_KEY=sk-ant-...
    uvicorn server:app --reload
Then open http://127.0.0.1:8000/
"""

import os
import uuid

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

APP_NAME = "feedback_card_demo"
CARD_TYPES = {"feedback_card"}


# Read the key from the environment — do NOT hardcode it.
if not os.environ.get("ANTHROPIC_API_KEY"):
    raise RuntimeError("Set ANTHROPIC_API_KEY before starting the server.")


# ---------------- Tool + agent (identical to app.py) ----------------

def show_feedback_card(question: str) -> dict:
    """Show the user a small feedback card (star rating + optional comment).

    Normal FunctionTool: returns immediately. The feedback comes back later
    as a fresh user message, not a resumed function response.
    """
    return {
        "ui_type": "feedback_card",
        "question": question,
        "fields": [
            {"name": "rating", "type": "stars", "max": 5},
            {"name": "comment", "type": "textarea", "optional": True},
        ],
    }


def build_agent() -> Agent:
    return Agent(
        model=LiteLlm(model="anthropic/claude-opus-4-8"),
        name="feedback_demo_agent",
        description="Answers questions and occasionally asks for feedback via a small fixed card.",
        instruction=(
            "You are a helpful assistant. After answering a user's question, if "
            "it seems like a substantial answer (not small talk), call "
            "show_feedback_card once to ask whether the answer was helpful. "
            "Do not call it more than once per answer, and do not call it for "
            "simple greetings.\n\n"
            "If a user message begins with '[Feedback submitted]', that is the "
            "user's answer to a feedback card you previously showed — thank them "
            "briefly and do NOT show another feedback card in response to it."
        ),
        tools=[show_feedback_card],
    )


# ---------------- Event helpers (identical to app.py) ----------------

def find_feedback_card(events) -> dict | None:
    for event in events:
        parts = event.content.parts if event.content else []
        for part in parts:
            fr = getattr(part, "function_response", None)
            if fr and fr.name == "show_feedback_card":
                result = fr.response
                print('bas', result)
                if result.get("ui_type") in CARD_TYPES:
                    return result
    return None


def get_final_text(events) -> str | None:
    for event in events:
        if event.is_final_response() and event.content and event.content.parts:
            texts = [p.text for p in event.content.parts if getattr(p, "text", None)]
            if texts:
                return "\n".join(texts)
    return None


# ---------------- Runner + per-client sessions ----------------

session_service = InMemorySessionService()
runner = Runner(agent=build_agent(), app_name=APP_NAME, session_service=session_service)

# Track which session_ids we've already created so we don't recreate them.
_known_sessions: set[str] = set()


async def ensure_session(session_id: str) -> None:
    """Create the ADK session on first use for this session_id."""
    if session_id in _known_sessions:
        return
    await session_service.create_session(
        app_name=APP_NAME, user_id=session_id, session_id=session_id
    )
    _known_sessions.add(session_id)


# ---------------- API ----------------

app = FastAPI()


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    reply: str | None
    card: dict | None
    session_id: str


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    session_id = req.session_id or uuid.uuid4().hex
    await ensure_session(session_id)

    content = types.Content(role="user", parts=[types.Part(text=req.message)])
    events = []
    async for event in runner.run_async(user_id=session_id, session_id=session_id, new_message=content):
        print(event)
        events.append(event)

    return ChatResponse(
        reply=get_final_text(events),
        card=find_feedback_card(events),
        session_id=session_id,
    )


# Serve the custom UI. Put index.html in ./static/
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse("static/index.html")

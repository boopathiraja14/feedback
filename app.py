"""
Streamlit demo: a Google ADK agent that asks for feedback via a small,
fixed-vocabulary "card" (star rating + optional comment) — rendered here
with real Streamlit widgets instead of ASCII art, and answered by sending
a plain new user turn back to the agent.

This is the same round-trip as Claude.ai's own structured cards: the tool
call (show_feedback_card) is a NORMAL FunctionTool and completes
immediately. The "response" to the card arrives later as an ordinary
chat message — no LongRunningFunctionTool, no function_call_id tracking,
no paused/resumed run.

Install:
    pip install streamlit google-adk litellm

Run:
    export ANTHROPIC_API_KEY=your_key_here
    streamlit run app.py
"""

import asyncio
import os

import streamlit as st
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

APP_NAME = "feedback_card_demo"
USER_ID = "local_user"
SESSION_ID = "local_session"


# The ENTIRE catalog of cards this demo supports. Fixed vocabulary, on
# purpose — this is the point being demonstrated, not a limitation to work
# around. Adding a new card type means adding a new entry here + a renderer
# below, never letting the model invent arbitrary UI.
CARD_TYPES = {"feedback_card"}

if not os.environ.get("ANTHROPIC_API_KEY"):
    st.error(
        "`ANTHROPIC_API_KEY` is not set.\n\n"
        "Export a valid key before launching Streamlit, e.g.\n\n"
        "```\nexport ANTHROPIC_API_KEY=sk-ant-...\nstreamlit run app.py\n```"
    )
    st.stop()


# ---------------- Tool ----------------

def show_feedback_card(question: str) -> dict:
    """Show the user a small feedback card (star rating + optional comment).

    This is a NORMAL function tool, not a LongRunningFunctionTool — it
    returns immediately. The agent's turn ends here; the feedback comes back
    later as a fresh user message, not as a resumed function response.

    Args:
        question: What you're asking the user to rate or comment on.

    Returns:
        A structured card payload for the frontend to render. Fixed shape:
        always exactly a star rating (1-5) and an optional comment field.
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


# ---------------- Event helpers ----------------

def find_feedback_card(events) -> dict | None:
    """Scans this turn's events for a completed show_feedback_card call and
    returns its structured result, or None if the agent didn't show one."""
    for event in events:
        parts = event.content.parts if event.content else []
        for part in parts:
            fr = getattr(part, "function_response", None)
            if fr and fr.name == "show_feedback_card":
                result = fr.response
                print(result, 'bas')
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


async def _run_turn(runner: Runner, text: str):
    content = types.Content(role="user", parts=[types.Part(text=text)])
    events = []
    async for event in runner.run_async(user_id=USER_ID, session_id=SESSION_ID, new_message=content):
        events.append(event)
    return events


def run_turn_sync(text: str):
    return asyncio.run(_run_turn(st.session_state.runner, text))


# ---------------- Streamlit state ----------------

def init_state():
    if st.session_state.get("initialized"):
        return

    session_service = InMemorySessionService()
    asyncio.run(
        session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID)
    )
    st.session_state.session_service = session_service
    st.session_state.runner = Runner(agent=build_agent(), app_name=APP_NAME, session_service=session_service)
    st.session_state.history = []  # [{"role": "user"|"agent", "text": str}, ...]
    st.session_state.pending_card = None  # feedback card waiting on the user
    st.session_state.initialized = True


def process_turn(user_text: str, display_text: str | None = None):
    """Send `user_text` to the agent as a new turn, log it + the reply, and
    stash any feedback card the agent asked for (clearing any stale one)."""
    st.session_state.history.append({"role": "user", "text": display_text or user_text})

    events = run_turn_sync(user_text)

    reply = get_final_text(events)
    if reply:
        st.session_state.history.append({"role": "agent", "text": reply})

    st.session_state.pending_card = find_feedback_card(events)


# ---------------- UI ----------------

st.set_page_config(page_title="ADK Feedback Card Demo", page_icon="⭐")
st.title("⭐ Google ADK Feedback Card Demo")
st.caption(
    "A plain FunctionTool returns a card payload → Streamlit renders it as "
    "real widgets → the click result is sent back as an ordinary new user "
    "turn. No LongRunningFunctionTool, no function_call_id plumbing."
)

init_state()

# Replay the conversation so far.
for msg in st.session_state.history:
    with st.chat_message("user" if msg["role"] == "user" else "assistant"):
        st.markdown(msg["text"])

# If the agent just asked for feedback, render the card as real widgets.
card = st.session_state.pending_card
if card:
    with st.chat_message("assistant"):
        st.markdown(f"**{card['question']}**")
        with st.form("feedback_form", clear_on_submit=True):
            rating = st.radio(
                "Rating",
                options=[1, 2, 3, 4, 5],
                format_func=lambda n: "⭐" * n,
                horizontal=True,
                index=4,
            )
            comment = st.text_area("Comment (optional)")
            submitted = st.form_submit_button("Submit feedback")

        if submitted:
            feedback_text = f"[Feedback submitted] rating={rating}"
            if comment.strip():
                feedback_text += f", comment={comment.strip()!r}"

            display = f"Submitted feedback: {'⭐' * rating}"
            if comment.strip():
                display += f" — {comment.strip()}"

            # Clear the card before rerunning so it doesn't render twice.
            st.session_state.pending_card = None
            process_turn(feedback_text, display_text=display)
            st.rerun()

# Normal chat input — disabled while a card is awaiting a response, mirroring
# how the CLI version blocks on input() until feedback comes back.
prompt = st.chat_input(
    "Ask something..." if not card else "Respond to the feedback card above first",
    disabled=bool(card),
)
if prompt:
    process_turn(prompt)
    st.rerun()
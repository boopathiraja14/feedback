"""
Minimal demo: a small, fixed-vocabulary "card" (rating + comment feedback)
returned by a normal FunctionTool, rendered by the CLI "frontend" below, and
answered by sending a plain new user turn back to the agent — no
LongRunningFunctionTool, no function_call_id tracking, no paused/resumed run.

This mirrors how Claude.ai's own structured cards round-trip: the tool call
completes immediately: the "response" arrives later as an ordinary message.

Run:
    export ANTHROPIC_API_KEY=your_key_here
    python agent.py
"""
import asyncio
import os

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
import os

APP_NAME = "feedback_card_demo"
USER_ID = "local_user"
SESSION_ID = "local_session"

# The ENTIRE catalog of cards this demo supports. Fixed vocabulary, on
# purpose — this is the point being demonstrated, not a limitation to work
# around. Adding a new card type means adding a new entry here + a renderer
# below, never letting the model invent arbitrary UI.
CARD_TYPES = {"feedback_card"}


if not os.environ.get("ANTHROPIC_API_KEY"):
    raise RuntimeError(
        "ANTHROPIC_API_KEY is not set. Export a valid key before running:\n"
        "    export ANTHROPIC_API_KEY=sk-ant-..."
    )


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


root_agent = Agent(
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


# ---------------- CLI "frontend": renders the card, collects the real answer ----------------

def render_card(card: dict) -> None:
    """Stand-in for a real UI renderer. A real frontend would draw an actual
    HTML/native card here from this same structured payload."""
    width = 46
    print("\n┌" + "─" * width + "┐")
    print("│ " + card["question"][:width - 2].ljust(width - 2) + " │")
    print("│ " + " " * (width - 2) + " │")
    print("│ " + "Rating:  ☆ ☆ ☆ ☆ ☆  (1-5)".ljust(width - 2) + " │")
    print("│ " + "Comment: (optional)".ljust(width - 2) + " │")
    print("└" + "─" * width + "┘\n")


def collect_feedback_response() -> str:
    """Simulates the user actually interacting with the rendered card."""
    rating = input("Your rating (1-5): ").strip()
    comment = input("Comment (optional, press enter to skip): ").strip()
    parts = [f"rating={rating}"]
    if comment:
        parts.append(f"comment={comment!r}")
    return "[Feedback submitted] " + ", ".join(parts)


def find_feedback_card(events) -> dict | None:
    """Scans this turn's events for a completed show_feedback_card call and
    returns its structured result, or None if the agent didn't show one."""
    for event in events:
        for part in getattr(event, "content", None).parts if event.content else []:
            fr = getattr(part, "function_response", None)
            if fr and fr.name == "show_feedback_card":
                result = fr.response
                if result.get("ui_type") in CARD_TYPES:
                    return result
    return None


async def _chat_loop() -> None:
    session_service = InMemorySessionService()
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID)
    runner = Runner(agent=root_agent, app_name=APP_NAME, session_service=session_service)

    print("Feedback Card Demo — ask anything (or 'quit')\n")

    async def send(text: str):
        content = types.Content(role="user", parts=[types.Part(text=text)])
        collected = []
        async for event in runner.run_async(user_id=USER_ID, session_id=SESSION_ID, new_message=content):
            collected.append(event)
            if event.is_final_response() and event.content and event.content.parts:
                print(f"agent> {event.content.parts[0].text}\n")
        return collected

    while True:
        user_text = input("you> ").strip()
        if user_text.lower() in {"quit", "exit"}:
            break

        events = await send(user_text)

        card = find_feedback_card(events)
        if card:
            render_card(card)
            feedback_text = collect_feedback_response()
            # This is the whole trick: just send it as a normal new turn.
            # No function_call_id, no FunctionResponse, no resumed run.
            await send(feedback_text)


if __name__ == "__main__":
    asyncio.run(_chat_loop())
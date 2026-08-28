"""
Feedback card for `adk web`, using the real A2UI protocol so that clicking
a rating in the browser sends the answer back to the agent automatically —
no manual "resend as new turn" glue code required, unlike the plain-CLI
demo (see ../feedback_card_demo/agent.py for that simpler, framework-agnostic
version).

Verified against a2ui-agent-sdk==0.5.0 installed locally: the exact card
JSON below was fed through the SDK's own MessageProcessor and passed
structural/topology validation before being included here.

IMPORTANT — please read before relying on this:
  - A2UI support in the ADK Python SDK (`SendA2uiToClientToolset`) is marked
    @experimental by Google as of this writing. It emits a runtime
    UserWarning and the API may change without notice.
  - `adk web`'s bundled frontend does contain built-in A2UI rendering
    (confirmed by the "a2ui" strings in its shipped JS bundle), and Google's
    own A2UI codelab demonstrates working action buttons in adk web. That's
    the basis for expecting click-to-send-back to work out of the box here.
  - What I could NOT verify from the SDK package alone: the exact internal
    step where a browser click (an A2uiClientAction message) gets converted
    into the next LLM turn inside `adk web`'s own server code — that glue
    lives in adk web's compiled frontend/backend, not in this pip package.
    Test this end-to-end in your environment; if the click doesn't
    automatically produce a new agent turn, the CLI demo's manual
    "resend as new turn" pattern is the reliable fallback.

Run:
    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=your_key_here
    adk web .
Then select this agent and ask it something substantial.
"""
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

from a2ui.adk.send_a2ui_to_client_toolset import SendA2uiToClientToolset
from a2ui.basic_catalog.provider import BasicCatalog
from a2ui.basic_catalog import constants as a2ui_const
from a2ui.inference_formats.direct_json.format import DirectJsonFormat
import os


# ---------------------------------------------------------------------------
# The ENTIRE UI vocabulary this agent is allowed to produce: one card shape.
# Verified structurally valid via a2ui.core.processing.MessageProcessor.
# Fixed on purpose — same "small, closed catalog" philosophy as the plain
# FunctionTool version, just expressed as an A2UI few-shot example instead
# of a Python dict, since with A2UI the LLM is the one emitting the JSON.
# ---------------------------------------------------------------------------
FEEDBACK_CARD_EXAMPLE = """
---BEGIN FEEDBACK_CARD_EXAMPLE---
When you want to ask the user for feedback on your last answer, emit EXACTLY
this shape (only the "text" value of the question may change):
[
  {"version": "v0.9", "createSurface": {"surfaceId": "feedback", "catalogId": "basic", "sendDataModel": true}},
  {"version": "v0.9", "updateComponents": {"surfaceId": "feedback", "components": [
    {"id": "root", "component": "Card", "child": "content"},
    {"id": "content", "component": "Column", "children": ["question", "rating-picker", "comment-field", "submit-btn"]},
    {"id": "question", "component": "Text", "text": "Was this answer helpful?", "variant": "h3"},
    {"id": "rating-picker", "component": "ChoicePicker",
      "options": [
        {"label": "1", "value": "1"}, {"label": "2", "value": "2"}, {"label": "3", "value": "3"},
        {"label": "4", "value": "4"}, {"label": "5", "value": "5"}
      ],
      "selections": {"path": "/feedback/rating"}, "maxAllowedSelections": 1},
    {"id": "comment-field", "component": "TextField", "label": "Comment (optional)",
      "value": {"path": "/feedback/comment"}, "textFieldType": "longText"},
    {"id": "submit-text", "component": "Text", "text": "Submit"},
    {"id": "submit-btn", "component": "Button", "child": "submit-text", "variant": "primary",
      "action": {"event": {"name": "submit_feedback",
        "context": {"rating": {"path": "/feedback/rating"}, "comment": {"path": "/feedback/comment"}}}}}
  ]}},
  {"version": "v0.9", "updateDataModel": {"surfaceId": "feedback", "path": "/feedback", "value": {"rating": null, "comment": ""}}}
]
Never invent a different card shape, different component types, or extra
fields. This is the only UI you are allowed to produce.
---END FEEDBACK_CARD_EXAMPLE---
"""

_catalog_config = BasicCatalog.get_config(version=a2ui_const.VERSION_0_9)

# SendA2uiToClientToolset needs an actual, fully-loaded A2uiCatalog — NOT the
# CatalogConfig that BasicCatalog.get_config() returns (that's just provider
# config, missing the server-to-client + common-types schemas the catalog
# needs). DirectJsonFormat does that loading; get_selected_catalog() also
# lets us prune to only the components this card actually uses, keeping the
# fixed-vocabulary intent explicit at the catalog level too.
_a2ui_format = DirectJsonFormat(version="0.9", catalogs=[_catalog_config])
_resolved_catalog = _a2ui_format.get_selected_catalog(
    allowed_components=["Card", "Column", "Text", "ChoicePicker", "TextField", "Button"],
)

feedback_toolset = SendA2uiToClientToolset(
    a2ui_enabled=True,
    a2ui_catalog=_resolved_catalog,
    a2ui_examples=FEEDBACK_CARD_EXAMPLE,
)

root_agent = Agent(
    model=LiteLlm(model="anthropic/claude-sonnet-5"),
    name="feedback_demo_agent_a2ui",
    description="Answers questions; asks for feedback via a real clickable A2UI card in adk web.",
    instruction=(
        "You are a helpful assistant. After giving a substantial answer "
        "(not for small talk or greetings), send the feedback card shown in "
        "your examples to ask whether the answer was helpful. Never call "
        "this more than once per answer, and never modify the card's shape "
        "beyond the question text.\n\n"
        "If you later receive a submit_feedback action/event with a rating "
        "and comment, thank the user briefly and do not show another "
        "feedback card in direct response to it."
    ),
    tools=[feedback_toolset],
)
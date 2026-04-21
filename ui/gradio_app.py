import os
import uuid
from pathlib import Path
from typing import Any

import gradio as gr
import httpx


API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
CHAT_ENDPOINT = f"{API_URL}/api/v1/chat"
REQUEST_TIMEOUT_SECONDS = float(os.getenv("API_TIMEOUT_SECONDS", "60"))

PDF_PATH = Path(
    os.getenv("PDF_PATH")
    or Path(__file__).resolve().parent.parent / "task" / "hipaa-combined.pdf"
).resolve()

EXAMPLE_QUESTIONS: list[str] = [
    "What is the overall purpose of HIPAA Part 160?",
    "Which part covers data privacy measures?",
    'What does "minimum necessary" mean in HIPAA terminology?',
    "Which entities are specifically regulated under HIPAA?",
    "What are the potential civil penalties for noncompliance?",
    "Does HIPAA mention encryption best practices?",
    "Can I disclose personal health information to family members?",
    "If a covered entity outsources data processing, which sections apply?",
    "Cite the specific regulation texts regarding permitted disclosures to law enforcement.",
]


def new_session_id() -> str:
    return str(uuid.uuid4())


def pdf_embed_html(pdf_path: Path) -> str:
    url = f"/gradio_api/file={pdf_path.as_posix()}"
    return (
        f'<iframe src="{url}" '
        f'width="100%" height="720px" '
        f'style="border: 1px solid #e5e5e5; border-radius: 6px;" '
        f'title="HIPAA combined PDF"></iframe>'
    )


async def call_chat_api(session_id: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    """
    Send a chat request to the backend and return the parsed JSON response.

    Request body matches POST /api/v1/chat contract:
        {"session_id": "<uuid>", "messages": [{"role": "...", "content": "..."}, ...]}
    """
    payload = {"session_id": session_id, "messages": messages}
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
        response = await client.post(CHAT_ENDPOINT, json=payload)
        response.raise_for_status()
        return response.json()


def render_error(error: Exception) -> str:
    return (
        f"**Could not reach `{CHAT_ENDPOINT}`**\n\n"
        f"`{type(error).__name__}: {error}`"
    )


async def handle_submit(
    message: str,
    history: list[dict[str, str]],
    session_id: str,
) -> tuple[list[dict[str, str]], str, str]:
    if not message.strip():
        return history, "", session_id

    session_id = session_id or new_session_id()
    history = history + [{"role": "user", "content": message}]

    try:
        data = await call_chat_api(session_id=session_id, messages=history)
    except httpx.HTTPError as error:
        history = history + [{"role": "assistant", "content": render_error(error)}]
        return history, "", session_id

    answer = (data.get("answer") or "").strip()
    returned_session = data.get("session_id") or session_id
    history = history + [{"role": "assistant", "content": answer}]
    return history, "", returned_session


def build_app() -> gr.Blocks:
    with gr.Blocks(title="HIPAA QA", fill_height=True) as app:
        session_state = gr.State()

        gr.Markdown(
            "# HIPAA QA\n\n"
            "Ask any question about the HIPAA combined document "
            "(Parts 160, 162, 164). Add words like *quote*, *verbatim* "
            "or *exact text* to request a literal citation from the source."
        )

        with gr.Row(equal_height=True):
            with gr.Column(scale=1, min_width=420):
                gr.Markdown("### Source document")
                gr.HTML(pdf_embed_html(PDF_PATH))

            with gr.Column(scale=1, min_width=420):
                chatbot = gr.Chatbot(
                    type="messages",
                    height=580,
                    show_copy_button=True,
                    label="Chat",
                )
                with gr.Row():
                    message_box = gr.Textbox(
                        placeholder="Ask a HIPAA question…",
                        show_label=False,
                        autofocus=True,
                        scale=8,
                        container=False,
                    )
                    submit_btn = gr.Button("Send", variant="primary", scale=1)
                clear_btn = gr.ClearButton([chatbot, message_box], value="Clear chat")
                gr.Examples(
                    examples=[[q] for q in EXAMPLE_QUESTIONS],
                    inputs=message_box,
                    label="Sample questions",
                    examples_per_page=10,
                )

        submit_inputs = [message_box, chatbot, session_state]
        submit_outputs = [chatbot, message_box, session_state]

        message_box.submit(handle_submit, inputs=submit_inputs, outputs=submit_outputs)
        submit_btn.click(handle_submit, inputs=submit_inputs, outputs=submit_outputs)
        clear_btn.click(new_session_id, outputs=session_state)
        app.load(new_session_id, outputs=session_state)

    return app


if __name__ == "__main__":
    build_app().queue().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7865")),
        allowed_paths=[str(PDF_PATH.parent)],
    )

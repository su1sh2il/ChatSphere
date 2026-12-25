
from __future__ import annotations

import re
import uuid
import html

import streamlit as st
import streamlit.components.v1 as components
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

st.set_page_config(
    page_title="ChatSphere",
    page_icon="💬",
    layout="wide",
)

from backend import (
    chatbot,
    delete_thread,
    get_thread_title,
    ingest_pdf,
    retrieve_all_threads,
    thread_document_metadata,
)


# =========================== Utilities ===========================

def generate_thread_id():
    return str(uuid.uuid4())


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["thread_titles"][thread_id] = "New Chat"
    st.session_state["message_history"] = []


def add_thread(thread_id):
    thread_id = str(thread_id)
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id):
    state = chatbot.get_state(
        config={"configurable": {"thread_id": str(thread_id)}}
    )
    return state.values.get("messages", [])


def clean_text(text: str) -> str:
    """Remove HTML <br> tags and literal escaped \\n strings."""
    if not text:
        return ""

    text = re.sub(r"<br\s*/?>", ", ", text, flags=re.IGNORECASE)
    text = text.replace("\\n", "\n")
    return text.strip()



def scroll_to_bottom():
    """Automatically scroll to the latest chat message."""
    components.html(
        """
        <script>
            const scrollChat = () => {
                const doc = window.parent.document;

                const main = doc.querySelector(
                    '[data-testid="stMain"]'
                );

                if (main) {
                    main.scrollTo({
                        top: main.scrollHeight,
                        behavior: "smooth"
                    });
                }

                const chatInput = doc.querySelector(
                    '[data-testid="stChatInput"]'
                );

                if (chatInput) {
                    chatInput.scrollIntoView({
                        behavior: "smooth",
                        block: "end"
                    });
                }
            };

            setTimeout(scrollChat, 300);
            setTimeout(scrollChat, 700);
        </script>
        """,
        height=0,
    )



# =========================== Custom Styling =======================

st.markdown(
    """
    <style>
        .main-title {
            font-size: 2rem;
            font-weight: 750;
            letter-spacing: -1px;
            margin-bottom: 0;
        }

        .main-subtitle {
            color: gray;
            font-size: 0.95rem;
            margin-top: 3px;
            margin-bottom: 20px;
        }

        .document-card {
            border: 1px solid rgba(128,128,128,0.3);
            border-radius: 12px;
            padding: 14px;
            margin-top: 8px;
            margin-bottom: 12px;
        }

        .document-name {
            font-weight: 650;
            font-size: 0.95rem;
            overflow-wrap: anywhere;
        }

        .document-details {
            color: gray;
            font-size: 0.82rem;
            margin-top: 7px;
        }

        .document-status {
            color: #16a34a;
            font-size: 0.82rem;
            font-weight: 600;
            margin-top: 9px;
        }

        .thread-details {
            color: gray;
            font-size: 0.8rem;
        }

        .document-context {
            border-radius: 10px;
            padding: 10px 14px;
            border: 1px solid rgba(22,163,74,0.35);
            margin-bottom: 15px;
            font-size: 0.88rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ======================= Session Initialization ===================

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = {
        str(tid): get_thread_title(tid)
        for tid in st.session_state["chat_threads"]
    }

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

add_thread(st.session_state["thread_id"])

thread_key = str(st.session_state["thread_id"])

thread_docs = st.session_state["ingested_docs"].setdefault(
    thread_key, {}
)

threads = st.session_state["chat_threads"][::-1]

selected_thread = None


# ============================ Sidebar ============================

with st.sidebar:

    # Application branding
    st.markdown("## 💬 ChatSphere")
    st.caption("AI-powered document assistant")

    st.divider()

    # New Chat
    if st.button(
        "➕  New Chat",
        use_container_width=True,
        type="primary",
    ):
        reset_chat()
        st.rerun()

    st.divider()

    # Thread ID hidden by default
    with st.expander("⚙️ Chat Details"):
        st.caption("Current Thread ID")
        st.code(thread_key, language=None)

    # ======================== PDF Upload ========================

    st.subheader("📄 Knowledge Base")

    uploaded_pdf = st.file_uploader(
        "Upload a PDF for this conversation",
        type=["pdf"],
    )

    if uploaded_pdf:

        if uploaded_pdf.name in thread_docs:

            st.info(
                f"📄 `{uploaded_pdf.name}` already processed "
                "for this chat."
            )

        else:

            with st.status(
                "Processing your PDF...",
                expanded=True,
            ) as status_box:

                summary = ingest_pdf(
                    uploaded_pdf.getvalue(),
                    thread_id=thread_key,
                    filename=uploaded_pdf.name,
                )

                # Preserve existing ingestion information
                summary["size_mb"] = uploaded_pdf.size / (1024 * 1024)

                thread_docs[uploaded_pdf.name] = summary

                status_box.update(
                    label="✅ PDF indexed successfully",
                    state="complete",
                    expanded=False,
                )

    # Get document metadata
    doc_meta = thread_document_metadata(thread_key)

    if not doc_meta and thread_docs:
        doc_meta = list(thread_docs.values())[-1]

    # Document information card
    if doc_meta:

        filename = html.escape(
            str(doc_meta.get("filename", "Uploaded PDF"))
        )

        pages = doc_meta.get("documents", 0)
        chunks = doc_meta.get("chunks", 0)
        size_mb = doc_meta.get("size_mb")

        size_text = (
            f" · {size_mb:.1f} MB"
            if size_mb is not None
            else ""
        )

        st.markdown(
            f"""
            <div class="document-card">
                <div class="document-name">
                    📕 {filename}
                </div>
                <div class="document-details">
                    {pages} pages · {chunks} chunks{size_text}
                </div>
                <div class="document-status">
                    ● Indexed successfully
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        st.info(
            "📂 No document uploaded. Upload a PDF to enable "
            "document-based conversations."
        )

    st.divider()

    # ======================== Past Conversations ========================

    st.subheader("💬 Past Conversations")

    if not threads:

        st.caption("No past conversations yet.")

    else:

        for thread_id in threads:

            tid_str = str(thread_id)

            label = (
                st.session_state["thread_titles"].get(tid_str)
                or get_thread_title(tid_str)
            )

            st.session_state["thread_titles"][tid_str] = label

            col1, col2 = st.columns([0.82, 0.18])

            with col1:

                if st.button(
                    label,
                    key=f"side-thread-{tid_str}",
                    use_container_width=True,
                    type=(
                        "primary"
                        if tid_str == thread_key
                        else "secondary"
                    ),
                ):
                    selected_thread = thread_id

            with col2:

                if st.button(
                    "🗑️",
                    key=f"delete-thread-{tid_str}",
                    help="Delete conversation",
                ):

                    delete_thread(tid_str)

                    st.session_state["chat_threads"] = [
                        t
                        for t in st.session_state["chat_threads"]
                        if str(t) != tid_str
                    ]

                    st.session_state["thread_titles"].pop(
                        tid_str, None
                    )

                    st.session_state["ingested_docs"].pop(
                        tid_str, None
                    )

                    # Start a new chat if the current chat is deleted
                    if tid_str == thread_key:
                        reset_chat()

                    st.rerun()


# ============================ Main Layout ========================

st.markdown(
    '<div class="main-title">ChatSphere AI Assistant</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-subtitle">'
    'Ask questions, analyze documents, search the web, '
    'calculate and explore information.'
    '</div>',
    unsafe_allow_html=True,
)


# ======================== Document-Aware Indicator ========================

if doc_meta:

    safe_filename = html.escape(
        str(doc_meta.get("filename", "Uploaded PDF"))
    )

    st.markdown(
        f"""
        <div class="document-context">
            📄 <b>Document-aware chat is active</b><br>
            <span style="color:gray">
                Responses about <b>{safe_filename}</b>
                will use your uploaded document.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

else:

    st.caption(
        "💡 General AI chat is active. Upload a PDF to ask "
        "questions about your documents."
    )


# ============================ Chat History ========================

for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):

        st.markdown(clean_text(message["content"]))


# ============================ Chat Input ==========================

user_input = st.chat_input(
    "Ask about your document or use tools..."
)


if user_input:

    # Set conversation title from the first message
    if (
        st.session_state["thread_titles"].get(
            thread_key, "New Chat"
        ) == "New Chat"
    ):

        clean_title = user_input.strip().replace("\n", " ")

        st.session_state["thread_titles"][thread_key] = (
            clean_title[:32]
            + ("..." if len(clean_title) > 32 else "")
        )

    # Save user message
    st.session_state["message_history"].append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    scroll_to_bottom()

    CONFIG = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
        "run_name": "chat_turn",
    }

    # ======================== Assistant Response ========================

    with st.chat_message("assistant"):

        status_holder = {"box": None}

        def ai_only_stream():

            for message_chunk, _ in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):

                # Tool execution status
                if isinstance(message_chunk, ToolMessage):

                    tool_name = getattr(
                        message_chunk, "name", "tool"
                    )

                    if status_holder["box"] is None:

                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` ...",
                            expanded=True,
                        )

                    else:

                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` ...",
                            state="running",
                            expanded=True,
                        )

                # Stream AI response
                if (
                    isinstance(message_chunk, AIMessage)
                    and message_chunk.content
                ):

                    chunk = re.sub(
                        r"<br\s*/?>",
                        ", ",
                        message_chunk.content,
                        flags=re.IGNORECASE,
                    )

                    yield chunk.replace("\\n", "\n")

        ai_message = st.write_stream(ai_only_stream())

        # Tool completion status
        if status_holder["box"] is not None:

            status_holder["box"].update(
                label="✅ Tool finished",
                state="complete",
                expanded=False,
            )

    # Save assistant response
    ai_message = clean_text(ai_message)

    st.session_state["message_history"].append(
        {
            "role": "assistant",
            "content": ai_message,
        }
    )

    # Document information
    doc_meta = thread_document_metadata(thread_key)

    if doc_meta:

        st.caption(
            f"📄 Document indexed: {doc_meta.get('filename')} "
            f"(chunks: {doc_meta.get('chunks')}, "
            f"pages: {doc_meta.get('documents')})"
        )

    scroll_to_bottom()


# ============================ Footer ==============================

st.divider()


# ======================== Conversation Switching ========================

if selected_thread:

    st.session_state["thread_id"] = str(selected_thread)

    messages = load_conversation(selected_thread)

    # Filter out ToolMessage and empty AIMessage tool-call stubs
    temp_messages = []

    for msg in messages:

        if isinstance(msg, HumanMessage):

            temp_messages.append(
                {
                    "role": "user",
                    "content": msg.content,
                }
            )

        elif isinstance(msg, AIMessage) and msg.content:

            temp_messages.append(
                {
                    "role": "assistant",
                    "content": clean_text(msg.content),
                }
            )

    st.session_state["message_history"] = temp_messages

    st.session_state["ingested_docs"].setdefault(
        str(selected_thread), {}
    )

    st.rerun()

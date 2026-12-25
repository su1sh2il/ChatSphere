from __future__ import annotations

import os
import sqlite3
import tempfile
from typing import Annotated, Any, Dict, Optional, TypedDict

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
import requests
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openrouter import ChatOpenRouter

load_dotenv()

# os.environ["HF_HUB_OFFLINE"] = "1"

# -------------------
# 1. LLM + embeddings
# -------------------
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2)

# Batch encoding speeds up embedding large PDFs on CPU
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"batch_size": 64},
)

# -------------------
# 2. PDF retriever store (per thread)
# -------------------
_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, dict] = {}


def _get_retriever(thread_id: Optional[str]):
    """Fetch the retriever for a thread if available."""
    if thread_id and str(thread_id) in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[str(thread_id)]
    return None


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Build a FAISS retriever for the uploaded PDF and store it for the thread.

    Returns a summary dict that can be surfaced in the UI.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        # Larger chunks + smaller overlap = ~35% fewer embeddings for large PDFs
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500, chunk_overlap=150, separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)

        vector_store = FAISS.from_documents(chunks, embeddings)
        # k=2 keeps retrieved context concise and speeds up LLM responses
        retriever = vector_store.as_retriever(
            search_type="similarity", search_kwargs={"k": 2}
        )

        _THREAD_RETRIEVERS[str(thread_id)] = retriever
        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

        return {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }
    finally:
        # The FAISS store keeps copies of the text, so the temp file is safe to remove.
        try:
            os.remove(temp_path)
        except OSError:
            pass


# -------------------
# 3. Tools
# -------------------
_ddg_search = DuckDuckGoSearchRun(region="us-en")


@tool
def search_tool(query: str) -> str:
    """Search the web using DuckDuckGo for current or general information."""
    try:
        return _ddg_search.invoke(query)
    except Exception as e:
        return f"Web search failed: {e}"


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }
    except Exception as e:
        return {"error": str(e)}


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA') 
    using Alpha Vantage with API key in the URL.
    """
    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey=YJZA89JC6IV1YAUE"
    )
    r = requests.get(url)
    return r.json()


@tool
def rag_tool(query: str, config: RunnableConfig) -> str:
    """
    Retrieve relevant information from the uploaded PDF for this chat thread.
    Use this tool for any questions about the user's document, book, author, resume, CV, skills, education, or CGPA.
    """
    thread_id = config.get("configurable", {}).get("thread_id")
    retriever = _get_retriever(thread_id)
    if retriever is None:
        return "No document indexed for this chat. Upload a PDF first."

    result = retriever.invoke(query)
    return "\n\n---\n\n".join(doc.page_content for doc in result)


tools = [search_tool, get_stock_price, calculator, rag_tool]
llm_with_tools = llm.bind_tools(tools)

# -------------------
# 4. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 5. Nodes
# -------------------
def chat_node(state: ChatState, config=None):
    """LLM node that may answer or request a tool call."""
    thread_id = None
    if config and isinstance(config, dict):
        thread_id = config.get("configurable", {}).get("thread_id")

    doc_meta = thread_document_metadata(thread_id) if thread_id else {}
    if doc_meta:
        filename = doc_meta.get("filename", "the uploaded PDF")
        doc_instruction = (
            f"A PDF document (`{filename}`) IS currently uploaded and indexed for this chat. "
            "For ANY question about this document (including its author, title, summary, "
            "personal details, resume, CV, education, CGPA, skills, or projects), you MUST "
            "call `rag_tool` FIRST—do NOT use `search_tool` to look up the uploaded PDF."
        )
    else:
        doc_instruction = (
            "No PDF document is currently uploaded for this chat. If the user asks about "
            "a personal document, ask them to upload a PDF."
        )

    system_message = SystemMessage(
        content=(
            f"You are a helpful assistant. {doc_instruction} "
            "You can also use the web search, stock price, and calculator tools when helpful. "
            "Always respond in clean, simple plain text or standard Markdown. "
            "Never include HTML tags like <br> or literal escaped characters like \\n in your output."
        )
    )

    messages = [system_message, *state["messages"]]
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}


tool_node = ToolNode(tools)

# -------------------
# 6. Checkpointer
# -------------------
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# -------------------
# 7. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)

# -------------------
# 8. Helpers
# -------------------
def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(str(checkpoint.config["configurable"]["thread_id"]))
    return list(all_threads)


def get_thread_title(thread_id: str) -> str:
    """Return a short, readable title derived from the thread's first user message."""
    try:
        state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
        messages = state.values.get("messages", [])
        for msg in messages:
            if getattr(msg, "type", None) == "human" and msg.content:
                title = msg.content.strip().replace("\n", " ")
                return title[:32] + ("..." if len(title) > 32 else "")
    except Exception:
        pass
    return "New Chat"


def delete_thread(thread_id: str) -> None:
    """Delete a thread's saved checkpoints from SQLite and clear its in-memory PDF data."""
    tid_str = str(thread_id)
    _THREAD_RETRIEVERS.pop(tid_str, None)
    _THREAD_METADATA.pop(tid_str, None)

    cursor = conn.cursor()
    for table in ("checkpoints", "writes"):
        try:
            cursor.execute(f"DELETE FROM {table} WHERE thread_id = ?", (tid_str,))
        except sqlite3.OperationalError:
            pass
    conn.commit()


def thread_has_document(thread_id: str) -> bool:
    return str(thread_id) in _THREAD_RETRIEVERS


def thread_document_metadata(thread_id: str) -> dict:
    return _THREAD_METADATA.get(str(thread_id), {})
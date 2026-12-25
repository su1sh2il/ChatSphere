# 💬 ChatSphere – Multi-Utility AI Chatbot

### An Intelligent Conversational AI Assistant Powered by LangGraph, Groq, RAG & FAISS

<p align="center">
  <b>One AI Assistant. Multiple Capabilities. Context-Aware Conversations.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" />
  <img src="https://img.shields.io/badge/LLM-Groq-orange" />
  <img src="https://img.shields.io/badge/Framework-LangGraph-green" />
  <img src="https://img.shields.io/badge/Frontend-Streamlit-red?logo=streamlit" />
  <img src="https://img.shields.io/badge/RAG-FAISS-blueviolet" />
  <img src="https://img.shields.io/badge/Embeddings-Hugging%20Face-yellow" />
</p>

---
<p align="center">
  <a href="https://chatsphere-dcgiu6ptfevkxzcnmsn2xo.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_Live_Demo-Open_ChatSphere-brightgreen?style=for-the-badge" alt="Live Demo">
  </a>
</p>

---

## 🚀 Overview

**ChatSphere** is a multi-utility AI-powered conversational assistant that brings conversational AI, external tools, document intelligence, and conversation management into one interface.

Built using **LangGraph, LangChain, Groq, and Streamlit**, the application can:

- Answer general questions through an LLM.
- Search the web using DuckDuckGo.
- Retrieve stock market information through Alpha Vantage.
- Perform mathematical calculations.
- Accept PDF documents and answer questions using Retrieval-Augmented Generation (RAG).
- Maintain separate conversations using thread-based memory.
- Stream AI responses to the user.

The project evolved from a simple chatbot into a tool-enabled, document-aware AI assistant through iterative development and problem-solving.

---

## 🏗️ System Architecture

ChatSphere follows a modular architecture with two main application layers:

1. **Frontend:** Streamlit handles the user interface, conversation history, PDF upload, and response display.
2. **Backend:** LangGraph manages conversation state, LLM interaction, conditional tool routing, and document retrieval.

### 1. Complete Project Architecture

```mermaid
flowchart TB
    USER(["👤 USER"])

    subgraph FRONTEND["FRONTEND — Streamlit"]
        direction TB
        UI["Chat Interface"]
        SIDEBAR["Sidebar"]
        HISTORY["Conversation History"]
        UPLOAD["PDF Upload"]
        STATUS["Document Status"]
        SESSION["Streamlit Session State"]

        UI <--> SESSION
        SIDEBAR --> HISTORY
        SIDEBAR --> UPLOAD
        UPLOAD --> STATUS
    end

    subgraph BACKEND["BACKEND — LangGraph"]
        direction TB
        CONFIG["Thread ID + Runnable Config"]
        GRAPH["Compiled StateGraph"]
        STATE["Chat State"]
        CHAT["Chat Node"]
        LLM["Groq LLM"]
        ROUTER{"tools_condition"}
        TOOLNODE["ToolNode"]
        RESPONSE["Final AI Response"]

        GRAPH --> STATE
        STATE --> CHAT
        CHAT <--> LLM
        CHAT --> ROUTER
        ROUTER -->|Tool Call| TOOLNODE
        ROUTER -->|No Tool Call| RESPONSE
        TOOLNODE --> CHAT
    end

    subgraph MEMORY["CONVERSATION MEMORY"]
        SQLITE[("SQLite Checkpointer")]
        THREADS["Thread-Based Checkpoints"]
        SQLITE --- THREADS
    end

    subgraph RAG["PDF DOCUMENT PROCESSING"]
        LOADER["PyPDFLoader"]
        SPLITTER["RecursiveCharacterTextSplitter"]
        EMBEDDING["Hugging Face Embeddings"]
        VECTOR[("FAISS Vector Store")]
        RETRIEVER["Thread-Based Retriever"]

        LOADER --> SPLITTER
        SPLITTER --> EMBEDDING
        EMBEDDING --> VECTOR
        VECTOR --> RETRIEVER
    end

    subgraph TOOLS["AVAILABLE TOOLS"]
        SEARCH["DuckDuckGo Search"]
        STOCK["Alpha Vantage Stock API"]
        CALC["Python Calculator"]
        RAGTOOL["PDF RAG Tool"]
    end

    USER --> UI
    UI <--> GRAPH
    SESSION --> CONFIG
    CONFIG --> GRAPH

    GRAPH <--> SQLITE

    UPLOAD --> LOADER

    TOOLNODE --> SEARCH
    TOOLNODE --> STOCK
    TOOLNODE --> CALC
    TOOLNODE --> RAGTOOL

    RAGTOOL --> RETRIEVER

    RESPONSE --> UI
    UI --> USER

    classDef frontend fill:#dbeafe,stroke:#2563eb,color:#111827
    classDef backend fill:#dcfce7,stroke:#16a34a,color:#111827
    classDef memory fill:#fef3c7,stroke:#d97706,color:#111827
    classDef rag fill:#ede9fe,stroke:#7c3aed,color:#111827
    classDef tools fill:#fce7f3,stroke:#db2777,color:#111827

    class UI,SIDEBAR,HISTORY,UPLOAD,STATUS,SESSION frontend
    class CONFIG,GRAPH,STATE,CHAT,LLM,ROUTER,TOOLNODE,RESPONSE backend
    class SQLITE,THREADS memory
    class LOADER,SPLITTER,EMBEDDING,VECTOR,RETRIEVER rag
    class SEARCH,STOCK,CALC,RAGTOOL tools
```

### 2. LangGraph Conversation Execution Flow

This diagram illustrates how a user query travels through the backend, how the LLM decides whether a tool is needed, and how the final response is generated.

```mermaid
flowchart TD
    A(["User Message"]) --> B["Frontend Sends Message"]
    B --> C["Thread ID + Configuration"]
    C --> D["LangGraph StateGraph"]
    D --> E["Chat Node"]
    E --> F["Groq GPT-OSS-20B"]
    F --> G{"Tool Call Required?"}

    G -->|No| H["AI Final Response"]
    G -->|Yes| I["tools_condition"]
    I --> J["ToolNode"]

    J --> K{"Selected Tool"}

    K --> L["DuckDuckGo Search"]
    K --> M["Stock Price API"]
    K --> N["Calculator"]
    K --> O["PDF RAG Retrieval"]

    L --> P["Tool Result"]
    M --> P
    N --> P
    O --> P

    P --> E
    H --> Q["Stream Response"]
    Q --> R(["Display in Streamlit"])
```

### 3. PDF Ingestion and RAG Architecture

```mermaid
flowchart TD
    A(["User Uploads PDF"]) --> B["PyPDFLoader"]
    B --> C["Extract Page Content"]
    C --> D["RecursiveCharacterTextSplitter"]
    D --> E["Generate Overlapping Chunks"]
    E --> F["Hugging Face Embedding Model"]
    F --> G[("FAISS Vector Store")]
    G --> H["Create Retriever"]
    H --> I["Associate Retriever with Thread ID"]

    J(["User Asks PDF Question"]) --> K["LLM Selects RAG Tool"]
    K --> L["Retrieve Relevant Chunks"]
    I --> L
    G --> L
    L --> M["Return Retrieved Context"]
    M --> N["LLM Generates Answer"]
    N --> O(["Response to User"])
```

**Current RAG configuration**

| Parameter | Configuration |
|---|---|
| PDF Loader | PyPDFLoader |
| Text Splitter | RecursiveCharacterTextSplitter |
| Chunk Size | 1,500 characters |
| Chunk Overlap | 150 characters |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Store | FAISS |
| Retrieval Method | Similarity Search |
| Top-K | 2 chunks |

### 4. Conversation Memory Architecture

```mermaid
flowchart TD
    A(["User Starts Conversation"]) --> B["Generate Unique Thread ID"]
    B --> C["Send Thread ID in Runnable Config"]
    C --> D["LangGraph StateGraph"]
    D <--> E[("SQLite Checkpointer")]
    E --> F["Save Conversation Checkpoint"]

    G(["User Returns to Conversation"]) --> H["Select Previous Thread"]
    H --> I["Retrieve Thread-Specific State"]
    I --> E
    E --> J["Restore Conversation History"]
    J --> K(["Continue Conversation"])

    L(["Delete Conversation"]) --> M["Delete Thread Checkpoints"]
```

SQLite stores LangGraph conversation checkpoints. Streamlit session state separately manages frontend information such as the currently selected conversation and displayed messages.

---

## 📈 Development Journey

ChatSphere was developed incrementally. Each phase introduced a new capability and improved the overall application.

```mermaid
flowchart TD
    A["PHASE 1<br/>Basic Conversational Chatbot"] --> B["PHASE 2<br/>Web Search Integration"]
    B --> C["PHASE 3<br/>Streamlit UI Development"]
    C --> D["PHASE 4<br/>Conversational Memory"]
    D --> E["PHASE 5<br/>PDF Upload and RAG"]
    E --> F["PHASE 6<br/>Multi-Utility AI Assistant"]

    A --> A1["Basic LLM Interaction"]
    B --> B1["External Information Retrieval"]
    C --> C1["Interactive Chat Interface"]
    D --> D1["Thread IDs and SQLite"]
    E --> E1["Embeddings, Chunking and FAISS"]
    F --> F1["Integrated AI Workflow"]

    classDef phase fill:#dbeafe,stroke:#2563eb,color:#111827
    classDef detail fill:#dcfce7,stroke:#16a34a,color:#111827

    class A,B,C,D,E,F phase
    class A1,B1,C1,D1,E1,F1 detail
```

### What Changed During Development?

| Phase | Development | Improvement |
|---|---|---|
| 1 | Basic chatbot | Implemented LLM-based conversations |
| 2 | Web search | Added external information retrieval |
| 3 | Streamlit interface | Built an interactive frontend |
| 4 | Conversational memory | Introduced thread-based conversations and SQLite checkpointing |
| 5 | RAG implementation | Added PDF processing, embeddings, chunking, and FAISS |
| 6 | Integration | Combined chatbot, tools, memory, and document intelligence |

---

## 🧪 Technical Challenges & How I Tackled Them

Developing ChatSphere involved more than integrating different libraries. I encountered practical issues while implementing memory and RAG, experimented with different approaches, and improved the architecture to address them.

### Challenge 1: Identifying and Managing Individual Conversations

<badge color="warning">Problem → Conversation Tracking</badge>

**What I faced**

After implementing conversational memory, I was initially unable to identify which conversation contained which messages.

Without introducing a unique conversation identifier, retrieving the correct conversation history and debugging individual conversations became difficult.

**How I tackled it**

1. Introduced a unique Thread ID for every conversation.
2. Passed the Thread ID through LangGraph's `RunnableConfig`.
3. Integrated SQLite checkpointing using `SqliteSaver`.
4. Implemented thread-specific conversation retrieval.
5. Added functionality to create, switch between, and delete conversations.

**Implementation flow**

```mermaid
flowchart TD
    A["Problem: Conversations Difficult to Identify"] --> B["Generate Unique Thread ID"]
    B --> C["Pass Thread ID to LangGraph"]
    C --> D["SQLite Checkpointing"]
    D --> E["Retrieve State by Thread ID"]
    E --> F["Conversation History Restored"]
    F --> G["Easier Debugging and Conversation Management"]
```

**Result**

Each conversation can be independently identified and retrieved. Thread-specific state also makes debugging and managing multiple conversations easier.

### Challenge 2: Finding the Right Chunk Size in RAG

<badge color="warning">Problem → Chunk Size Optimization</badge>

**What I faced**

During RAG implementation, I experimented with different chunk sizes and observed two problems:

- **Larger chunks:** Sometimes made precise retrieval difficult because each chunk contained more information than was needed for a specific question.
- **Smaller chunks:** Sometimes separated related information, reducing the context available to the LLM.

Finding the right balance between retrieval precision and contextual completeness was challenging.

**How I tackled it**

1. Experimented with different chunk sizes.
2. Compared the effect of larger and smaller chunks on retrieval.
3. Selected a practical chunk size of 1,500 characters.
4. Used FAISS similarity search to retrieve the two most relevant chunks.

### Challenge 3: Sentence Fragmentation and Context Loss

<badge color="warning">Problem → Broken Context Across Chunks</badge>

**What I faced**

While splitting documents, some sentences or related information were divided between consecutive chunks.

This could cause the retriever to return a chunk without enough surrounding context, resulting in incomplete information being passed to the LLM.

**How I tackled it**

Introduced overlapping chunks using `RecursiveCharacterTextSplitter`.

- Selected a chunk size of 1,500 characters.
- Introduced an overlap of 150 characters.
- Allowed consecutive chunks to share some text.
- Used the overlap to preserve context around chunk boundaries.

**Chunking concept**

```mermaid
flowchart TD
    A["Original Document"] --> B["Text Splitting"]

    B --> C["Chunk 1"]
    B --> D["Chunk 2"]
    B --> E["Chunk 3"]

    C --> F["Shared Context"]
    D --> F
    E --> F

    F --> G["Improved Context Continuity"]
```

**Conceptual view of overlapping chunks**

```text
Original Document
       |
       v
+---------------------------+
| Chunk 1                   |
| Text A + Text B           |
+---------------------------+
             |
             | 150-character overlap
             v
       +---------------------------+
       | Chunk 2                   |
       | Text B + Text C           |
       +---------------------------+
                    |
                    | 150-character overlap
                    v
              +---------------------------+
              | Chunk 3                   |
              | Text C + Text D           |
              +---------------------------+
```

**Result**

Overlapping chunks help preserve surrounding context when information crosses chunk boundaries. The current implementation uses a 1,500-character chunk size and 150-character overlap.

### Problem-Solving Summary

| Problem | Approach | Implementation |
|---|---|---|
| Difficult to identify conversations | Introduced unique identifiers | Thread IDs |
| Conversation history management | Added persistent checkpointing | LangGraph + SQLite |
| Debugging individual conversations | Retrieved state by thread | RunnableConfig |
| Larger chunks affecting retrieval precision | Experimented with chunk sizes | 1,500-character chunks |
| Smaller chunks losing context | Balanced chunk size and overlap | RecursiveCharacterTextSplitter |
| Sentences fragmented across chunks | Introduced overlapping text | 150-character overlap |
| Finding relevant PDF information | Vector similarity retrieval | FAISS, Top-K = 2 |

**Key Learning:** These challenges helped me understand that reliable AI applications require careful state management, document preprocessing, retrieval configuration, and iterative experimentation.

---

## 🧠 Core Features

### 1. Conversational AI

- General-purpose question answering.
- Groq GPT-OSS-20B language model.
- Context-aware multi-turn conversations.
- Streaming responses.

### 2. Intelligent Tool Calling

The LLM can select from four available tools based on the user's query.

| Tool | Technology | Functionality |
|---|---|---|
| Web Search | DuckDuckGo | Search external information |
| Stock Price | Alpha Vantage | Retrieve stock market quotes |
| Calculator | Python | Addition, subtraction, multiplication, and division |
| PDF Retrieval | FAISS + RAG | Retrieve relevant information from uploaded documents |

### 3. Retrieval-Augmented Generation

- Upload PDF documents.
- Extract content using PyPDFLoader.
- Split documents into overlapping chunks.
- Generate embeddings using Hugging Face.
- Index embeddings using FAISS.
- Retrieve relevant document chunks.
- Generate answers using retrieved context.

### 4. Conversation Management

- Unique Thread ID for each conversation.
- SQLite-based checkpointing.
- Conversation history retrieval.
- Switch between previous conversations.
- Delete individual conversations.

### 5. Interactive Streamlit Interface

- Sidebar conversation history.
- PDF upload and document status.
- Thread ID hidden under chat details.
- Document-aware chat indicator.
- Improved message formatting.
- Streaming AI responses.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| AI Orchestration | LangGraph |
| LLM Provider | Groq |
| Language Model | openai/gpt-oss-20b |
| LLM Integration | LangChain |
| Embeddings | Hugging Face Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| PDF Processing | PyPDFLoader |
| Text Splitting | RecursiveCharacterTextSplitter |
| Conversation Checkpointing | SQLite |
| Web Search | DuckDuckGo |
| Financial Data | Alpha Vantage API |
| Environment Management | Python dotenv |

---

## 📂 Project Structure

```text
ChatSphere/
│
├── frontend.py             # Streamlit frontend
├── backend.py              # LangGraph backend and tools
├── chatbot.db              # SQLite conversation checkpoints
├── .env                    # API credentials (not committed)
├── .gitignore              # Git ignored files
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation
```

---

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.10 or above
- Git
- Groq API key
- Alpha Vantage API key

### 1. Clone the Repository

```bash
git clone https://github.com/USERNAME/ChatSphere.git
cd ChatSphere
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_api_key
```

Ensure that `backend.py` reads the Alpha Vantage key from the environment before publishing the repository. Do not commit API credentials.

### 5. Download the Embedding Model

The backend enables Hugging Face offline mode. Download or cache the model before running the application:

```python
from sentence_transformers import SentenceTransformer

SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
```

### 6. Run ChatSphere

```bash
streamlit run frontend.py
```

Open:

```text
http://localhost:8501
```

---

## 🔐 Security & Configuration

- Keep API keys in environment variables.
- Never commit `.env` files to GitHub.
- Exclude virtual environments and unnecessary generated files from Git.
- Avoid exposing uploaded documents and conversation data.
- Monitor external API usage limits.

---

## ⚡ Engineering Highlights

| Engineering Concept | Implementation |
|---|---|
| Agentic AI | LLM-driven tool selection |
| Graph-Based Workflows | LangGraph StateGraph |
| Persistent Conversation State | SQLite Checkpointing |
| Thread-Based Memory | Unique Thread IDs |
| Retrieval-Augmented Generation | PDF-based RAG |
| Text Preprocessing | Recursive Character Splitting |
| Context Preservation | Overlapping Chunks |
| Vector Similarity Search | FAISS |
| Embedding Generation | Hugging Face |
| Tool Integration | LangChain Tools and ToolNode |
| Response Streaming | LangGraph message streaming |
| Modular Development | Separate frontend and backend |

---

## 🚧 Future Improvements

- **Persistent Vector Storage:** Save FAISS indexes to disk so PDF retrievers survive backend restarts.
- **Advanced Retrieval:** Explore hybrid search, reranking, and alternative chunking strategies.
- **Source Citations:** Display PDF page references with generated answers.
- **Multi-User Support:** Add authentication and isolated user data.
- **Conversation Export:** Export previous conversations.
- **Deployment:** Containerize the application with Docker and deploy it to a cloud platform.
- **Observability:** Introduce LLM tracing, latency monitoring, and token usage tracking.

---

## 🎯 Project Impact

ChatSphere demonstrates how a basic conversational chatbot can evolve into a multi-utility AI assistant through incremental engineering and problem-solving.

The project brings together:

- LLM-powered conversations.
- Intelligent tool selection and execution.
- Thread-based conversation management.
- PDF document understanding through RAG.
- Vector search and contextual retrieval.
- An interactive, streaming user interface.

It also provided practical experience in debugging conversation state, experimenting with retrieval parameters, preserving document context, and designing graph-based AI workflows.

---

## 👨‍💻 Author

**Sushil Kumar**

M.Tech – Operations Research & Data Analytics  
Indian Institute of Technology (IIT) Kharagpur

**Areas of Interest:**  
Artificial Intelligence | Machine Learning | Data Science | Generative AI | LLMs | RAG | Agentic AI

- GitHub: [Your GitHub Profile](https://github.com/su1sh2il)
- LinkedIn: [Your LinkedIn Profile](https://www.linkedin.com/in/sushil-kumar-66765b421/)

---

<p align="center">
  <b>ChatSphere – Making AI Conversations More Intelligent, Context-Aware, and Useful.</b>
</p>

# 🤖 Agentic RAG Demo

> **Intelligent RAG system powered by Azure OpenAI (NIQ CIS) + FAISS + Flask + Streamlit**

## 🏗️ Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Streamlit UI  │────▶│  Flask Backend  │────▶│  Azure OpenAI   │
│   (Port 8501)   │     │   (Port 5000)   │     │   (NIQ CIS)     │
└─────────────────┘     └────────┬────────┘     └─────────────────┘
                                 │
                        ┌────────▼────────┐
                        │  FAISS Vector   │
                        │     Store       │
                        └─────────────────┘
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment
Copy `.env_example` to `.env` and fill in your NIQ CIS Azure OpenAI credentials:
```bash
cp .env_example .env
```

### 3. Start the Flask Backend
```bash
python flask_app.py
```
Backend runs at: http://localhost:5000

### 4. Start Streamlit UI (new terminal)
```bash
streamlit run streamlit_app.py
```
UI opens at: http://localhost:8501

### 5. Load Sample Documents
Click "📥 Load Samples" in the sidebar

### 6. Start Chatting!
Ask questions like:
- "What is Agentic RAG?"
- "Tell me about NielsenIQ"
- "What is FAISS?"
- "What is sqrt(144)?"
- "What time is it?"
- "What is sqrt(2048)?"
- "What time is it?"

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check |
| `GET` | `/api/test-llm` | Test Azure OpenAI connection |
| `POST` | `/api/chat` | Full agent pipeline (route → retrieve/tool → generate → evaluate) |
| `POST` | `/api/ingest` | Add document to FAISS store |
| `POST` | `/api/ingest-sample` | Load built-in sample documents |
| `POST` | `/api/search` | Direct FAISS similarity search |
| `GET` | `/api/documents` | List all documents |
| `GET` | `/api/memory/{session_id}` | View conversation history |

## 🔧 Agent Pipeline

```
Query → Router → [direct|retrieve|tool] → Generator → Evaluator → Response
           │           │         │
           │           │         └─▶ Calculator, DateTime
           │           └─▶ FAISS Vector Search
           └─▶ Direct LLM Response
```

## 📁 Project Structure

```
agentic-rag/
├── flask_app.py      # Backend with Azure OpenAI + FAISS
├── streamlit_app.py  # Chat UI
├── requirements.txt  # Python dependencies
├── .env              # Azure OpenAI config
└── README.md         # This file
```

## 🔑 Key Features

1. **Intelligent Routing** — Agent picks optimal path (direct/retrieve/tool)
2. **FAISS Vector Search** — Fast similarity search for document retrieval
3. **Self-Evaluation** — Confidence scoring on every response
4. **Tool Execution** — Calculator, date/time tools
5. **Session Memory** — Multi-turn conversation context
6. **Full Observability** — Every reasoning step is logged

---
Built for FE Tech Talks | Azure OpenAI + FAISS + Flask + Streamlit

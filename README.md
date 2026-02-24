# 🤖 Multi-Agent Orchestration with LangGraph + RAG

> **A beginner-friendly project for understanding how multiple AI agents work together!**
> **Uses OpenAI GPT as primary, with Gemini & Groq as automatic fallbacks**

---

## 📖 What is This Project?

This project demonstrates **Multi-Agent Orchestration** — a system where multiple AI agents
collaborate to complete a task, just like a team of people working together!

### Key Concepts:

| Concept | Explanation |
|---------|-------------|
| **Agent** | An AI that performs a specific task (like a team member with a role) |
| **Orchestration** | Coordinating multiple agents to work together in a defined flow |
| **LangGraph** | A framework by LangChain for building agent workflows as graphs |
| **RAG** | Retrieval Augmented Generation — giving the AI access to your own documents |
| **State** | Shared data that flows between agents (like a shared notebook) |

---

## 🤖 LLM Strategy: Smart Fallback System

This project uses a **smart fallback system** for LLM providers:

```
🔵 OpenAI GPT (gpt-4o-mini)        ← PRIMARY (tried first)
        │
        ▼ (if fails)
🟢 Google Gemini (gemini-2.0-flash) ← FALLBACK #1
        │
        ▼ (if fails)
🟠 Groq / LLaMA (llama-3.3-70b)    ← FALLBACK #2
```

| Component | Primary | Fallback #1 | Fallback #2 |
|-----------|---------|-------------|-------------|
| **All Agents** | OpenAI GPT | Google Gemini | Groq LLaMA |
| **Embeddings** | OpenAI `text-embedding-3-small` | Google `embedding-001` | — |

> 💡 **Why fallbacks?** API keys can expire, hit rate limits, or not be set up.
> Instead of crashing, the system gracefully tries the next provider!
> This is a common pattern in production AI systems.

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    USER ASKS A QUESTION                      │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│              🔍 RESEARCHER AGENT (Node 1)                   │
│                                                             │
│   • Takes the user's question                               │
│   • Uses RAG to search through documents                    │
│   • Retrieves relevant information via FAISS                │
│   • Passes findings to the next agent                       │
│   • LLM: OpenAI → Gemini → Groq (fallback)                 │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│              ✍️  WRITER AGENT (Node 2)                       │
│                                                             │
│   • Receives the research findings                          │
│   • Crafts a well-written response                          │
│   • Uses the retrieved context for accuracy                 │
│   • Handles both first drafts AND revisions                 │
│   • LLM: OpenAI → Gemini → Groq (fallback)                 │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│              🔎 REVIEWER AGENT (Node 3)                     │
│                                                             │
│   • Reviews the draft for quality                           │
│   • Checks if the answer addresses the question             │
│   • Decides: ✅ Approve OR 🔄 Send back to Writer           │
│   • Max 2 revisions (prevents infinite loops!)              │
│   • LLM: OpenAI → Gemini → Groq (fallback)                 │
└──────────────────────────┬──────────────────────────────────┘
                           │
                    ┌──────┴──────┐
                    │  Decision?  │
                    └──────┬──────┘
                     ╱           ╲
                ✅ Approve    🔄 Revise
                   │              │
                   ▼              ▼
            ┌──────────┐   ┌───────────┐
            │   END    │   │  Writer   │
            │ (Output) │   │  (Again)  │
            └──────────┘   └───────────┘
```

---

## 🔧 Setup Instructions

### Step 1: Install Python
Make sure you have **Python 3.10+** installed. Check with:
```bash
python --version
```

### Step 2: Create a Virtual Environment (Recommended)
```bash
# Create virtual environment
python -m venv venv

# Activate it (Windows)
venv\Scripts\activate

# Activate it (Mac/Linux)
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Set Up Your API Keys
You need **at least 1 key** (OpenAI preferred). More keys = better fallback!

1. Copy the example env file:
   ```bash
   copy .env.example .env    # Windows
   cp .env.example .env      # Mac/Linux
   ```
2. Open `.env` and add your keys:

   | Key | Priority | Where to Get It |
   |-----|----------|-----------------|
   | `OPENAI_API_KEY` | 🔵 **Primary** | https://platform.openai.com/api-keys |
   | `GOOGLE_API_KEY` | 🟢 Fallback #1 | https://aistudio.google.com/apikey (FREE!) |
   | `GROQ_API_KEY` | 🟠 Fallback #2 | https://console.groq.com/keys (FREE!) |

### Step 5: Run the Project!
```bash
python main.py
```

---

## 📁 Project Structure

```
multi_agent_langgraph/
│
├── main.py                    # 🚀 Entry point — run this!
├── requirements.txt           # 📦 Python dependencies
├── .env.example               # 🔑 API key template
├── .env                       # 🔒 Your actual API keys (create this!)
├── README.md                  # 📖 You are here!
│
├── knowledge_base/            # 📚 Documents for RAG
│   └── sample_docs.txt        # Sample knowledge documents
│
├── rag/                       # 🔍 RAG Pipeline
│   ├── __init__.py
│   ├── document_loader.py     # Loads and splits documents into chunks
│   ├── embeddings.py          # OpenAI embeddings (fallback: Gemini)
│   └── retriever.py           # FAISS similarity search engine
│
├── agents/                    # 🤖 Individual Agents
│   ├── __init__.py
│   ├── llm_provider.py        # 🔄 Smart LLM fallback (OpenAI→Gemini→Groq)
│   ├── researcher.py          # 🔍 Research Agent (RAG search)
│   ├── writer.py              # ✍️ Writer Agent (draft answers)
│   └── reviewer.py            # 🔎 Reviewer Agent (quality check)
│
└── graph/                     # 🔀 LangGraph Orchestration
    ├── __init__.py
    ├── state.py               # Shared state definition (TypedDict)
    └── workflow.py            # Graph: nodes, edges, conditional routing
```

---

## 🎓 Learning Path

### Phase 1: Understand the Basics
1. **Read this README** — Get the big picture
2. **Read `graph/state.py`** — Understand the shared state
3. **Read `knowledge_base/sample_docs.txt`** — See the knowledge base

### Phase 2: Understand RAG
4. **Read `rag/document_loader.py`** — How documents are loaded & split
5. **Read `rag/embeddings.py`** — How text becomes vectors (with fallback!)
6. **Read `rag/retriever.py`** — How FAISS similarity search works

### Phase 3: Understand Agents & Fallback
7. **Read `agents/llm_provider.py`** — The smart fallback system
8. **Read `agents/researcher.py`** — How research is done with RAG
9. **Read `agents/writer.py`** — How answers are drafted & revised
10. **Read `agents/reviewer.py`** — How quality is checked

### Phase 4: Understand Orchestration
11. **Read `graph/workflow.py`** — How agents are connected in a graph
12. **Read `main.py`** — The full pipeline end-to-end
13. **Run `main.py`** — Watch it all come together! 🎉

---

## 💡 Key Takeaways

- **Agents are like team members** — each has a specific role
- **The graph defines the workflow** — who works first, who works next
- **State is the shared workspace** — agents read from and write to it
- **RAG gives agents knowledge** — they search YOUR documents
- **Conditional edges** allow loops — reviewer can send work back
- **Smart fallback** ensures reliability — if one LLM fails, try the next!
- **OpenAI is primary** — but Gemini & Groq are ready as backups

---

## 🚀 Next Steps (Try These!)

1. Add a **4th agent** (e.g., "Fact Checker" or "Summarizer")
2. Add more documents to the `knowledge_base/` folder
3. Try different questions and see how agents respond
4. Modify the reviewer to be stricter or more lenient
5. Set different LLMs per agent (edit `llm_provider.py`)
6. Add a **conversation memory** so the system remembers past questions
7. Add a **web interface** using Streamlit or Gradio

---

Made with ❤️ for first-year students learning about AI agents!

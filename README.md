# Local RAG and Tool-Using Agent (Ollama + LangChain)

This repository contains two entry points:

- `rag_local.py`: Build a local Retrieval-Augmented Generation (RAG) pipeline over a PDF using Chroma + Ollama embeddings + an Ollama-served chat model.
- `agent_local.py`: Run a tool-using agent (LLM) that can call custom tools. You can extend it to call the RAG retriever as a tool.

## Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed and running (`ollama serve`)
- Recommended: macOS/Linux (Windows WSL works)

## Quickstart

### 1) Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Prepare environment variables
Copy `.env.example` to `.env` and adjust as needed.
```bash
cp .env.example .env
```

### 4) Prepare data
Place your PDF in `data/` and update `PDF_FILENAME` in `rag_local.py` if needed. A placeholder name `llama2.pdf` is referenced by default.

### 5) Pull required Ollama models
These are referenced by default; pull them (or change model names in code):
```bash
ollama pull nomic-embed-text
ollama pull qwen3:8b
```

### 6) Run RAG pipeline
```bash
python rag_local.py
```
This will:
- Load and split your PDF.
- Build embeddings and index into a local Chroma DB (`chroma_db/`).
- Create a RAG chain and run a couple of example queries.

### 7) Run the Agent
```bash
python agent_local.py
```
This will:
- Initialize a tool-using agent with a datetime tool.
- Run a few example prompts showing tool use.

## Wiring Agent to RAG (Optional)
You can expose the RAG retriever as a tool so the agent can decide when to call it. High-level steps:
- In `rag_local.py`, factor a function like `ask_rag(question: str) -> str` that loads/creates the vector store and invokes the RAG chain.
- In `agent_local.py`, wrap it with `@tool` and add to `tools`.

## Project Structure
```
data/
  your.pdf
rag_local.py
agent_local.py
README.md
requirements.txt
.env.example
.gitignore
```

## Notes
- Ensure `ollama serve` is running before executing scripts.
- On first run, embedding and indexing may take time depending on PDF size.
- The Chroma DB persists in `chroma_db/`.



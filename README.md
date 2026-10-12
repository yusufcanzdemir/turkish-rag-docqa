# turkish-rag-docqa
A Turkish question-answering assistant over institutional documents, built with Retrieval-Augmented Generation. Every answer is grounded in and cited to its source, and the assistant explicitly says when it doesn’t know. Includes a systematic comparison of RAG configurations using open-source LLMs.

---
This capstone project develops a Retrieval-Augmented Generation (RAG) assistant that answers Turkish questions over institutional document collections, using publicly available ÖSYM documents (exam guides, regulations, and university placement guides) as a case study. Each answer is linked to the exact source document and page it was derived from, and the system explicitly abstains when the answer is not found in the documents. Beyond building the assistant, the project systematically compares RAG configurations (chunking strategies, Turkish embedding models, vector databases, sparse and dense retrieval combined through hybrid search, and cross-encoder re-ranking) using open-source language models. Configurations are evaluated on answer accuracy, citation consistency, hallucination rate, and response latency, and the best-performing combination powers the final question-answering interface.
---

## Status

✅ **Phase 5 – Web interface** (done) · next: Phase 6

| Phase | Description                               | Status      |
|-------|-------------------------------------------|-------------|
| 0     | Environment and repository skeleton       | Done        |
| 1     | Data collection and PDF parsing           | Done        |
| 2     | Chunking (baseline)                       | Done        |
| 3     | Embedding and indexing                    | Done        |
| 4     | Dense retrieval and answer generation     | Done        |
| 5     | Web interface (FastAPI + HTML)            | Done        |
| 6     | Evaluation framework                      | Planned     |
| 7     | BM25 and hybrid search                    | Planned     |
| 8     | Re-ranking                                | Planned     |
| 9     | Experiment matrix                         | Planned     |
| 10    | Analysis and final release                | Planned     |

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com/) for running open-source LLMs locally

## Setup

```powershell
# Windows (PowerShell)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# PyTorch with CUDA first (pick the CUDA build matching your GPU/driver; cu130 for RTX 50xx)
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install -e .
```

```bash
# Linux / macOS
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # or the CPU build
pip install -r requirements.txt
pip install -e .
```

Pull the default local LLM (requires a running Ollama server):

```bash
ollama pull qwen3.5:4b
```

## Usage

```bash
# 1. Put the source PDFs into data/raw/ (see data/README.md)
# 2. Parse and clean them into data/processed/pages/*.jsonl
python scripts/ingest.py --config configs/baseline.yaml
# 3. Split the pages into chunks with citation metadata -> data/processed/chunks/baseline.jsonl
python scripts/build_chunks.py --config configs/baseline.yaml
# 4. Embed the chunks and build the vector index -> indexes/chroma
python scripts/build_index.py --config configs/baseline.yaml
# 5. Search the index (retrieval only, no LLM yet); omit the question for interactive mode
python scripts/search.py "Sınav ücretini hangi bankalara yatırabilirim?" -k 5
# 6. Ask a question: cited answer from the local LLM (Ollama must be running)
python scripts/ask.py "ALES eşit ağırlık puanında sözel testin ağırlığı kaç?"
# 7. Start the API + web UI, then open http://127.0.0.1:8000 (API explorer: /docs)
#    The UI remembers the conversation (follow-up questions), lets you quote part of an
#    answer and opens cited PDF pages in a side panel.
uvicorn app.api:app
```

## Development

```bash
ruff check .          # lint
ruff format .         # format
pytest                # run tests
```

## Project structure

```
app/                 # FastAPI backend (api.py) and web UI (static/)
configs/             # YAML experiment configs
scripts/             # CLI entry points (ingest, build_chunks, build_index, search, ask, ...)
src/rag_assistant/   # Core library (ingestion, chunking, retrieval, generation, ...)
tests/               # Unit tests
data/                # Documents (not committed) and evaluation set, see data/README.md
docs/                # Design decisions, architecture and experiment log
```

## License

Code is released under the [MIT License](LICENSE). ÖSYM documents are not included and remain the property of ÖSYM.

# turkish-rag-docqa
A Turkish question-answering assistant over institutional documents, built with Retrieval-Augmented Generation. Every answer is grounded in and cited to its source, and the assistant explicitly says when it doesn’t know. Includes a systematic comparison of RAG configurations using open-source LLMs.

---
This capstone project develops a Retrieval-Augmented Generation (RAG) assistant that answers Turkish questions over institutional document collections, using publicly available ÖSYM documents (exam guides, regulations, and university placement guides) as a case study. Each answer is linked to the exact source document and page it was derived from, and the system explicitly abstains when the answer is not found in the documents. Beyond building the assistant, the project systematically compares RAG configurations (chunking strategies, Turkish embedding models, vector databases, sparse and dense retrieval combined through hybrid search, and cross-encoder re-ranking) using open-source language models. Configurations are evaluated on answer accuracy, citation consistency, hallucination rate, and response latency, and the best-performing combination powers the final question-answering interface.
---

## Status

✅ **Phase 8 – Re-ranking** (done) · next: Phase 9 (experiment matrix)

Results on the 35-question set with `qwen3.5:4b` (details in [docs/experiments.md](docs/experiments.md)).
Hybrid retrieval (dense + Turkish BM25, fused with RRF) is the default configuration; cross-encoder
re-ranking was tested and is off by default because it lowered answer quality (D-020).

| Config | Hit@1 | Hit@5 | MRR@10 | Correct answers | Hallucinated sentences | Unanswerable refused | Mean latency |
|---|---|---|---|---|---|---|---|
| dense (baseline) | 0.60 | 0.84* | 0.70* | 0.48 (human) · 0.40 (judge) | 0.32 (human) · 0.25 (judge) | 9/10 | 2.9 s |
| **hybrid** | **0.72** | **0.88** | 0.78 | 0.52 (judge) | 0.20 (judge) | 9/10 | 3.1 s |
| hybrid + bge-reranker-v2-m3 | 0.72 | 0.84 | 0.78 | 0.48 (judge) | 0.27 (judge) | 7/10 | 3.9 s |
| hybrid + Qwen3-Reranker-0.6B | 0.72 | 0.88 | 0.79 | 0.44 (judge) | 0.20 (judge) | 6/10 | 4.7 s |

Judge numbers are relative indicators only (agreement with human labels: kappa ≈ 0.3, D-016).
\* Re-measured after the HNSW fix (D-021); the dense answer metrics are from the earlier index
(Hit@5 0.80), where one relevant chunk was missed.

| Phase | Description                               | Status      |
|-------|-------------------------------------------|-------------|
| 0     | Environment and repository skeleton       | Done        |
| 1     | Data collection and PDF parsing           | Done        |
| 2     | Chunking (baseline)                       | Done        |
| 3     | Embedding and indexing                    | Done        |
| 4     | Dense retrieval and answer generation     | Done        |
| 5     | Web interface (FastAPI + HTML)            | Done        |
| 6     | Evaluation framework                      | Done        |
| 7     | BM25 and hybrid search                    | Done        |
| 8     | Re-ranking                                | Done        |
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

Pull the default local LLM, and the judge model if you run the evaluation:

```bash
ollama pull qwen3.5:4b
ollama pull qwen3.5:9b   # LLM judge (see docs/decisions.md, D-016)
```

## Usage

```bash
# 1. Put the source PDFs into data/raw/ (see data/README.md)
#    Every script uses configs/hybrid.yaml unless --config is given (DEFAULT_CONFIG).
# 2. Parse and clean them into data/processed/pages/*.jsonl
python scripts/ingest.py
# 3. Split the pages into chunks with citation metadata -> data/processed/chunks/hybrid.jsonl
python scripts/build_chunks.py
# 4. Embed the chunks and build the vector index -> indexes/chroma (one collection per config;
#    the BM25 index is built in memory at start-up)
python scripts/build_index.py
# 5. Search (retrieval only, no LLM); omit the question for interactive mode
python scripts/search.py "Sınav ücretini hangi bankalara yatırabilirim?" -k 5
# 6. Ask a question: cited answer from the local LLM
#    (Ollama is started in the background if needed: generation.auto_start in the config)
python scripts/ask.py "ALES eşit ağırlık puanında sözel testin ağırlığı kaç?"
# 7. Start the API + web UI, then open http://127.0.0.1:8000 (API explorer: /docs)
#    The UI remembers the conversation (follow-up questions), lets you quote part of an
#    answer and opens cited PDF pages in a side panel.
uvicorn app.api:app
```

### Evaluation

The evaluation set and its format are described in [data/eval/README.md](data/eval/README.md).
Every run writes its config, environment, summary and per-question results to `results/`.

```bash
# Validate the hand-made question set against the processed pages
python scripts/check_eval_set.py
# Retrieval metrics: Hit@k, Recall@k, MRR (no LLM); each config needs its chunks (and index)
python scripts/eval_retrieval.py --config configs/baseline.yaml
# Full pipeline + rule-based answer metrics (abstention, key facts, citations, latency)
python scripts/eval_answers.py --config configs/hybrid.yaml
# LLM judge: sentence-level hallucination and answer correctness (judges in configs/judges.yaml)
python scripts/judge_answers.py --run results/<timestamp>_baseline_answers --judge qwen3.5:9b
# Blind human review: write review.yaml, label it, then measure judge-human agreement
python scripts/export_review.py --run results/<timestamp>_baseline_answers
python scripts/score_review.py --run results/<timestamp>_baseline_answers
# Abstention threshold: score distribution plot and threshold sweep
python scripts/calibrate_threshold.py --run results/<timestamp>_baseline_answers
# Comparison report (Markdown tables, per-question changes, Hit@k and accuracy-vs-latency charts)
python scripts/compare_runs.py --name my_comparison     --retrieval results/<ts>_baseline_retrieval results/<ts>_hybrid_retrieval     --answers results/<ts>_baseline_answers results/<ts>_hybrid_answers
```

```bash
# Experiment matrix (retrieval only): every combination of the axes in a matrix file;
# chunks and indexes are built when missing and shared between configs (D-022)
python scripts/run_matrix.py --matrix configs/matrix/phase8_check.yaml
# Abstention signal: does the reranker score separate unanswerable questions better than cosine?
python scripts/compare_gate_signals.py --name my_signals     --runs results/<ts>_rerank_bge_retrieval results/<ts>_rerank_qwen_retrieval
```

Experiment configs: `baseline` (dense), `bm25_*` (stemming variants), `hybrid`, `hybrid_k*`
(RRF constant sweep), `rerank_bge` / `rerank_qwen` (hybrid + cross-encoder re-ranking of the top
20). Each is a copy of `baseline.yaml` that differs only in its `retrieval` (and `reranking`)
section. Chunks files and indexes are named after the settings they depend on, so configs with
the same chunking and embedding share them; run `build_chunks.py` and `build_index.py` with
`--config` before evaluating a config with new settings (`run_matrix.py` does this itself).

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
scripts/             # CLI entry points (ingest, build_index, ask, eval_*, judge_answers, ...)
src/rag_assistant/   # Core library (ingestion, chunking, retrieval, generation, evaluation, ...)
tests/               # Unit tests
data/                # Documents (not committed) and evaluation set, see data/README.md
results/             # Experiment runs: config, environment, metrics, judge and human labels
docs/                # Design decisions and experiment log
```

## License

Code is released under the [MIT License](LICENSE). ÖSYM documents are not included and remain the property of ÖSYM.

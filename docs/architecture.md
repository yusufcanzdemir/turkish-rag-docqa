# Architecture

The system answers Turkish questions over ÖSYM documents with Retrieval-Augmented Generation:
it finds the passages that contain the answer, lets a local LLM answer only from them, cites
every statement with its source page, and says "Bu bilgi dokümanlarda yer almıyor." when the
documents do not contain the answer. Every component is chosen in a YAML config
(`configs/*.yaml`); experiments change the config, not the code.

Final configuration (`configs/final_struct_rerank.yaml`, the default, D-029): structure-aware
chunks prefixed with the document title and section heading, E5-large embeddings, hybrid
retrieval (dense + Turkish BM25, RRF), identical chunks removed, bge-reranker-v2-m3 over the top 20,
`qwen3.5:4b` with the strict prompt, layer-1 threshold 0.80.

## Overview

```
 Offline (once per config)                         Online (per question)
 ─────────────────────────                         ─────────────────────
 data/raw/*.pdf                                    question (+ conversation history)
   │ ingestion: PyMuPDF lines + tables,              │ rewrite follow-up into a standalone
   │ header/footer removal, tables as Markdown       │ question (LLM, only with history)
   │ or one record per row (D-006, D-025)            ▼
   ▼                                               retriever ── dense (E5 + Chroma) ─┐
 data/processed/pages/*.jsonl                         │      └─ BM25 (Turkish) ──────┤ RRF
   │ chunking: fixed size / structure / semantic      │      (optional reranker,     │ fusion
   │ + metadata (file, title, year, page, section)    │       dedup of identical     │
   ▼                                                  │       chunks)  ◄─────────────┘
 data/processed/chunks/<strategy>-<hash>.jsonl        ▼
   │ embedding (passage prefix), fp16              layer 1: best dense cosine < min_score?
   ▼                                                  │ yes → "Bu bilgi dokümanlarda yer almıyor."
 Chroma collection idx-<hash>                         ▼ no
 (BM25 index is built in memory at start-up)       LLM (Ollama, local) with a grounding prompt:
                                                     answer only from the context, cite [n],
                                                     else the fixed refusal sentence (layer 2)
                                                      ▼
                                                   citations resolved to (document, page,
                                                   section, text) → API / web UI
```

## Components

Each component has a small interface (a `typing.Protocol`) and a registry from which the config
picks the implementation.

| Package | Interface | Implementations | Config section |
|---|---|---|---|
| `ingestion` | `Parser` | `PyMuPDFParser`; cleaning (`cleaning.py`), table filter and record rendering (`tables.py`) | `ingestion` |
| `chunking` | `Chunker` | `FixedSizeChunker`, `StructureChunker`, `SemanticChunker`; shared metadata in `assemble.py` | `chunking` |
| `embedding` | `Embedder` | `SentenceTransformerEmbedder` (model-card prefixes enforced) | `embedding` |
| `vectorstore` | `VectorStore` | `ChromaStore` (cosine, HNSW `ef_search` 500) | `vectorstore` |
| `retrieval` | `Retriever` | `DenseRetriever`, `BM25Retriever` (own implementation, Turkish tokenizer), `HybridRetriever` (RRF), `DedupRetriever` | `retrieval` |
| `reranking` | `Reranker` | `CrossEncoderReranker` (bge-reranker-v2-m3, Qwen3-Reranker), `RerankingRetriever` | `reranking` |
| `generation` | `LLM` | `OllamaClient`, `TransformersFewShotClient` (base models, few-shot prompt, D-032); prompts, citation resolution, two-layer abstention (`answer.py`) | `generation`, `conversation` |
| `evaluation` | – | metrics, retrieval and answer evaluation, LLM judge, human review, threshold calibration, offline gate analysis, context replay for generator comparisons, run comparison, experiment matrix | – |

`diagnostics.py` checks the setup (Python, packages, device, Ollama, PDFs, chunks, index, model cache) for `scripts/doctor.py` and the UI's system status panel (`/api/diagnostics`); `utils/device.py` resolves `device: auto` to CUDA, Apple MPS or CPU.

`pipeline.py` builds every component from a config (`PipelineConfig`, `build_rag_from_config`)
and names generated files by content: the chunks file after a hash of the processed pages, the
`chunking` section and the chunking code; the Chroma collection after a hash of the index
signature (embedding model, prefixes, fp16, pinned revision and bf16 when set, chunks file,
`ef_search`). Configs with the same
settings share files; a changed setting never reuses stale ones (D-022).

## Turkish-specific choices

- `utils/text.turkish_lower` maps `I→ı` and `İ→i`; `str.lower()` is wrong for Turkish (D-002).
- BM25 tokens: Turkish lowercasing, suffix after an apostrophe dropped ("Kozan'daki" → "kozan"),
  numbers kept whole ("0,50", "1.200"), stop words removed, Snowball stemming (D-017).
- E5 models need `query: ` / `passage: ` prefixes; instruction-tuned embedders need an
  `Instruct: ...` query prefix, Bilge-embedding a Turkish `Yönerge: ...` one; the embedder
  refuses a config that forgets them (D-008, D-024, D-030). Models that ship their own code
  (`trust_remote_code`) are loaded only from a pinned `revision`.
- The prompts are Turkish; the answer language is Turkish.

## "I don't know" in two layers

1. Retrieval gate: if the best **dense cosine** similarity of the question is below
   `retrieval.min_score` (0.80 for E5-large), the LLM is not called. Hybrid and re-ranked results
   carry this cosine as `gate_score`, because RRF and reranker scores are on other scales
   (D-011, D-018, D-020).
2. Prompt: the LLM must answer only from the numbered context and reply with the fixed refusal
   sentence when the context is insufficient; paraphrased refusals are detected too (D-010, D-011).
   A stricter variant also refuses near-miss questions about another exam, year or programme
   (`generation.system_prompt: strict`, D-027).

## Interfaces for users

- `scripts/ask.py`: command-line question answering; `scripts/search.py`: retrieval only.
- `app/api.py` (FastAPI): `POST /api/ask` (question, history, optional quote) returns the answer,
  citations with document, page, section and text, abstention reason and timings;
  `GET /api/health`; `GET /api/diagnostics` (setup checks); `GET /pdf/{file}` serves the source PDFs; `/` is the web UI
  (`app/static`) with conversation memory, quoting and a PDF side panel opening the cited page.
  The config is chosen with `RAG_CONFIG` (default `DEFAULT_CONFIG` in `pipeline.py`).
- Errors of `/api/ask` carry a complete Turkish message the UI shows as is: 503 while the models
  load, 503 when the GPU is out of memory (if this happens while loading, the next question
  starts a new load, so a model that Ollama unloads later does not need a server restart),
  503 when Ollama is unreachable (`LLMUnavailableError`), 500 for anything else.
- `AskResponse.support` (`high`, `medium`, `low` or null): band of the top reranker score,
  thresholds in `reranking.support` of the config (D-036); the UI shows it as a badge under the
  answer. Null when the answer is a refusal or the config has no reranker.
- Uploaded PDFs (`src/rag_assistant/documents.py`, `DocumentStore`): `POST /api/documents`
  (raw PDF body) stores the file under `data/uploads/<sha256[:12]>/`, writes a config derived from
  the main one (own paths, `document` prompt) and runs ingest → chunk → index in a background
  thread with the already loaded embedder (`ingestion/run.py` is the same code `scripts/ingest.py`
  uses). `GET /api/documents` lists them with their stage; `POST /api/ask` takes
  `document: <id>`; `DELETE /api/documents/<id>` drops the collection and the folder;
  `GET /documents/<id>/pdf` serves the file for the PDF panel.
- Streaming and model choice (D-038): `POST /api/ask/stream` takes the same body as `/api/ask`
  and returns NDJSON lines `{"type": "stage" | "rewritten" | "token" | "done" | "error", ...}`;
  `done` carries the full `AskResponse`, `error` a status and the same Turkish message. The
  request is validated before streaming (422/503 as JSON). Both endpoints take
  `model: <ollama model>`; `GET /api/models` lists the installed chat models. The chosen model
  only writes the answer (rewrite and retrieval unchanged); clients are cached per model.
- Marked sources: cited sources get `pdf_url` with `?hl=<key>`; `GET /pdf/{file}?hl=` and
  `GET /documents/<id>/pdf?hl=` return the PDF with the chunk highlighted on its page
  (`highlight.py`, PyMuPDF); unknown keys or errors serve the plain PDF.
- Statistics view of the web UI (left rail, `#stats`): `GET /api/stats` returns every finished run
  under `results/` (including matrix runs), the matrix tables, the abstention-signal reports, the
  labelled runs of `results/final/report_spec.yaml`, the question set and the drafts, read from
  the files (`evaluation/dashboard.py`, reused while no input file changes);
  `GET /api/stats/run?run=<id>` returns the per-question records of one run, only for folders
  inside `results/`. Charts are hand-written SVG (`app/static/charts.js`) with a categorical
  palette validated for the dark surface; `app/static/stats.js` builds the sections.

## Evaluation

- `data/eval/questions.yaml`: hand-made question set with gold pages and key facts
  (format in `data/eval/README.md`); LLM-drafted, human-reviewed extensions in `data/eval/drafts/`.
- `scripts/eval_retrieval.py`: Hit@k, Recall@k, MRR, latency, GPU memory.
- `scripts/eval_answers.py`: full pipeline; abstention, key-fact accuracy, citation accuracy,
  latency.
- `scripts/judge_answers.py`: sentence-level hallucination and correctness by a local judge
  LLM (`qwen3.5:9b`, chosen by agreement with blind human labels, D-016).
- `scripts/run_matrix.py`: every combination of a matrix of config patches (retrieval screening).
- `scripts/compare_runs.py`, `scripts/compare_gate_signals.py`, `scripts/calibrate_threshold.py`:
  reports and charts.
- Every run writes its config, environment (packages, GPU, git commit), question-set hash,
  summary and per-question records to `results/`.

## Hardware and models

Developed on an RTX 5050 Laptop GPU (8 GB). Embedding E5-large in fp16 (1.1 GB), LLM
`qwen3.5:4b` (Q4_K_M, 3.3 GB) in Ollama, judge `qwen3.5:9b`. Everything runs locally; no paid
API is used. The experimental Bilge-embedding-1B config (bf16, 2.4 GB) leaves too little memory
for the LLM, which then runs partly on the CPU (D-030). Bilge-9B-base runs with transformers in NF4 4-bit
(5.3 GiB with its embedding table in RAM, up to 6.4 GiB with a 4.5k-token prompt) and cannot
share the GPU with the Ollama models; replay runs and the judge therefore run one after the
other (D-032).

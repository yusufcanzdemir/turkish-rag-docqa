# turkish-rag-docqa
A Turkish question-answering assistant over institutional documents, built with Retrieval-Augmented Generation. Every answer is grounded in and cited to its source, and the assistant explicitly says when it doesn’t know. Includes a systematic comparison of RAG configurations using open-source LLMs.

---
This capstone project develops a Retrieval-Augmented Generation (RAG) assistant that answers Turkish questions over institutional document collections, using publicly available ÖSYM documents (exam guides, regulations, and university placement guides) as a case study. Each answer is linked to the exact source document and page it was derived from, and the system explicitly abstains when the answer is not found in the documents. Beyond building the assistant, the project systematically compares RAG configurations (chunking strategies, Turkish embedding models, vector databases, sparse and dense retrieval combined through hybrid search, and cross-encoder re-ranking) using open-source language models. Configurations are evaluated on answer accuracy, citation consistency, hallucination rate, and response latency, and the best-performing combination powers the final question-answering interface.
---

## Status

✅ **All phases done** · evaluation set extended to 148 questions and the final configuration
re-chosen on it (2026-12, D-029); TÜBİTAK's Bilge-embedding-1B evaluated against it (2026-12,
D-030), the layer-1 gate re-checked with cross-validation (D-031), Bilge-9B-base tried as a
few-shot generator (D-032) and two more instruction-tuned generators compared (D-037). Remaining ideas are listed
under [Limitations and future work](#limitations-and-future-work).

**Final configuration** (`configs/final_struct_rerank.yaml`, default of the UI and scripts, D-029):
structure-aware chunks that start with the document title and section heading,
`intfloat/multilingual-e5-large` embeddings in Chroma, hybrid retrieval (dense + Turkish BM25, fused
with RRF), identical chunks removed, `BAAI/bge-reranker-v2-m3` re-ranking of the top 20, local
`qwen3.5:4b` via Ollama with a strict grounding prompt, and a two-layer "I don't know".
Architecture: [docs/architecture.md](docs/architecture.md).

### Results on the extended set (148 questions: 123 answerable, 25 unanswerable)

| Config | Hit@1 | Hit@5 | MRR@10 | Gold page in context | Correct (judge) | Hallucinated sentences (judge) | Unanswerable refused | Mean latency |
|---|---|---|---|---|---|---|---|---|
| dense (baseline) | 0.36 | 0.63 | 0.48 | 0.67 | 0.35 | 0.23 | 22/25 | 3.4 s |
| previous final (`final_strict`, D-027) | 0.50 | 0.76 | 0.59 | 0.77 | 0.40 | 0.24 | 21/25 | 3.2 s |
| previous final + bge reranker | 0.63 | 0.81 | 0.71 | 0.83 | 0.40 | 0.23 | 20/25 | 3.5 s |
| **final** (structure + title + bge) | **0.67** | **0.83** | **0.74** | **0.85** | **0.54** | **0.16** | 21/25 | 3.6 s |

Judge = `qwen3.5:9b`; its numbers are relative indicators only (agreement with human labels:
kappa ≈ 0.3, D-016). Rule-based strict accuracy ranks "previous final + bge" first (0.42 vs 0.38);
the choice rests on all measures together (D-029). Details:
[docs/experiments.md](docs/experiments.md) ("Phase 9.5–9.6"); design decisions:
[docs/decisions.md](docs/decisions.md).

### Experimental: Bilge-embedding-1B (TÜBİTAK BİLGEM)

`configs/bilge_embed.yaml` swaps E5-large for
[`BILGEM-AI/Bilge-embedding-1B`](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) and keeps
everything else. Same machine, same day (148 questions):

| Embedding | Hit@1 | Hit@5 | MRR@10 | Strict acc. | Correct (judge) | Unanswerable refused | Layer-1 AUC | Mean latency (8 GB GPU) |
|---|---|---|---|---|---|---|---|---|
| E5-large (default) | 0.67 | 0.83 | 0.74 | 0.37 | 0.48 | 21/25 | 0.70 | 5.0 s |
| Bilge-embedding-1B | 0.65 | 0.83 | 0.73 | 0.41 | 0.53 | 21/25 | 0.60 | 11.5 s |

The answer differences are not significant (McNemar p ≈ 0.3) and no larger than the change of
the same E5 config between two machines; the Bilge score separates unanswerable questions worse
(layer 1 is off in its config), and on an 8 GB GPU it pushes part of the LLM to the CPU. E5-large
stays the default (D-030). The model is gated (accept the Bilge Community License on Hugging Face
and run `hf auth login`) and runs code from its repository, pinned to a reviewed commit. A public
product built with it must show "Built with Bilge" and link https://bilge.gov.tr/license.

### Experimental: Bilge-9B-base as the generator (few-shot)

Bilge-9B-base is a base model (no instruction tuning, no chat template), so
`configs/bilge9b_fewshot.yaml` (v1) and `configs/bilge9b_fewshot_v2.yaml` prompt it with worked
examples (`generation/fewshot.py`) and run it with transformers in 4 bit (bitsandbytes NF4; Ollama
cannot load its tokenizer). `scripts/replay_answers.py` gives it exactly the contexts the final
config retrieved, so only the generator differs (148 questions, judge `qwen3.5:9b`):

| Generator | Correct (judge) | Hallucinated sentences | Strict acc. | Answerable refused | Unanswerable refused | Mean latency |
|---|---|---|---|---|---|---|
| qwen3.5:4b (default) | 0.48 | 0.18 | 0.37 | 0.20 | 21/25 | 5.0 s |
| Bilge-9B-base, v1 prompt | 0.15 | 0.55 | 0.05 | 0.60 | 24/25 | 5.0 s |
| Bilge-9B-base, v2 prompt | 0.15 | 0.43 | 0.08 | 0.34 | 19/25 | 6.0 s |

The gap is significant (McNemar p ≈ 5e-8); tables are the weakest point (3 of 51 correct, qwen
23). Without instruction tuning the model is not a usable generator here (D-032).

### Other instruction-tuned generators

The same replay with two non-Qwen models that fit the 8 GB GPU (`configs/gemma3_4b.yaml`,
`configs/aya_expanse_8b.yaml`; open weights, Gemma Terms of Use and CC BY-NC 4.0):

| Generator | Correct (judge) | Hallucinated sentences | Strict acc. | Answerable refused | Unanswerable refused | Mean latency |
|---|---|---|---|---|---|---|
| qwen3.5:4b (default) | 0.48 | 0.18 | 0.37 | 0.20 | 21/25 | 5.0 s |
| gemma3:4b | 0.28 | 0.42 | 0.34 | 0.33 | 18/25 | 3.4 s |
| aya-expanse:8b | 0.34 | 0.37 | 0.30 | 0.11 | 11/25 | 8.3 s |

qwen is ahead on the judge's verdicts (McNemar p = 4e-5 and 0.01); strict accuracy alone does not
separate the three. gemma refuses a third of the answerable questions but answers 7 unanswerable
ones; aya answers almost everything, refuses only 11 of 25 unanswerable questions and cites no
source in 32 % of its answers. qwen3.5:4b stays (D-037).

### Results on the first set (35 questions: 25 answerable, 10 unanswerable)

Full report with charts:
[results/final/20261018-190117_final/report.md](results/final/20261018-190117_final/report.md).

| Config | Corpus | Hit@1 | Hit@5 | MRR@10 | Correct (judge) | Hallucinated sentences (judge) | Unanswerable refused | Mean latency |
|---|---|---|---|---|---|---|---|---|
| dense (Phase 6 baseline) | 5 guides | 0.60 | 0.84* | 0.70* | 0.40 (human: 0.48) | 0.25 (human: 0.32) | 9/10 | 2.9 s |
| hybrid (Phase 7) | 5 guides | 0.72 | 0.88 | 0.78 | 0.52 | 0.20 | 9/10 | 3.1 s |
| hybrid + Qwen3 reranker (Phase 8) | 5 guides | 0.72 | 0.88 | 0.79 | 0.44 | 0.20 | 6/10 | 4.7 s |
| hybrid | + placement guide | 0.56 | 0.88 | 0.68 | 0.44 | 0.24 | 6/10 | 3.2 s |
| `final_strict` (D-027) | + placement guide | **0.76** | **0.96** | **0.82** | **0.56** | 0.21 | 7/10 | 3.5 s |

"+ placement guide": the 775-page 2026 YKS programmes and quotas guide, ~22,700 programme rows
(chunks: 1,640 → 14,466). Judge = `qwen3.5:9b`; its numbers are relative indicators only
(agreement with human labels: kappa ≈ 0.3, D-016). With 25 answerable questions one question is
0.04 of a metric. \* Re-measured after the HNSW fix (D-021).

Main findings:
- Hybrid retrieval, Turkish stemming for BM25 and document titles in front of every chunk gave
  large gains; titles also make retrieval robust to the 9× larger corpus, where plain hybrid loses
  through shifted BM25 statistics (D-017, D-018, D-023, D-025).
- On 35 questions cross-encoder re-ranking and structure-aware chunking looked useless (D-020,
  D-023); on the larger, table-heavy 148-question set they are the best combination (D-029).
  Small evaluation sets can mislead design decisions.
- Other embedding models do not beat E5-large once BM25 is fused in (D-024).
- Refusing near-miss questions (another year, a related exam) is the weakest point.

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
| 9     | Experiment matrix                         | Partly done (see below) |
| 10    | Analysis and final release                | Done        |

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com/) for running open-source LLMs locally

## Setup

**Quick start on another computer:** [prompt.md](prompt.md) is a step-by-step setup guide
written for an AI coding assistant (or a person): install, data, checks and a smoke test.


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
# Linux
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # or the CPU build
pip install -r requirements.txt
pip install -e .
```

```bash
# macOS (Apple silicon): the PyPI build of PyTorch includes the Apple GPU backend (MPS)
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.14.1
pip install -r requirements.txt   # bitsandbytes (Phase 13 experiment only) is skipped on macOS
pip install -e .
```

`device: auto` in the configs picks an NVIDIA GPU (CUDA), else the Apple GPU (MPS), else the
CPU. Half precision is used on CUDA only; on MPS and CPU the models run in float32.

Without a system Python 3.11 (e.g. Ubuntu 22.04 ships 3.10), [uv](https://docs.astral.sh/uv/)
can provide one without root rights:

```bash
python3 -m pip install --user uv
uv python install 3.11
uv venv --python 3.11 --seed .venv && source .venv/bin/activate
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install -r requirements.txt && uv pip install -e .
```

Pull the default local LLM, and the judge model if you run the evaluation:

```bash
ollama pull qwen3.5:4b
ollama pull qwen3.5:9b   # LLM judge (see docs/decisions.md, D-016)
```

### Ready-made data for another machine

Building the index is the slow step without an NVIDIA GPU (E5-large on a 12-core CPU:
~1.4 chunks/s, about 2.5 hours for the 12,063 ÖSYM chunks). `scripts/export_bundle.py` packs
the processed text, the chunks and only the configs' collections of the vector index into one
zip (~100 MB for the ÖSYM and MEB configs; vectors are copied, not recomputed):

```bash
python scripts/export_bundle.py --config configs/final_struct_rerank.yaml \
    --config configs/meb_biology.yaml --out turkish-rag-data.zip
# on the other machine, in the project root (PDFs still go into data/raw/):
unzip turkish-rag-data.zip -d .
```

Checked in a clean copy of the repository: doctor.py passes, and retrieval on the 148 questions
gives the same metrics (141 of 148 rankings identical; the rest differ where HNSW, an
approximate search, orders near-equal scores differently after re-insertion).

### Check the setup

```bash
python scripts/doctor.py
```

checks Python, the pinned packages, the device, Ollama and its model, the source PDFs (SHA-256
against `data/sources.yaml`), the extracted pages, the chunks, the vector index and the
Hugging Face model cache, and prints the command that fixes each problem. The web UI shows the
same checks: click the status indicator at the top right (it opens by itself when a check fails).

## Usage

```bash
# 1. Put the source PDFs into data/raw/ (see data/README.md)
#    Every script uses configs/final_struct_rerank.yaml unless --config is given (DEFAULT_CONFIG).
#    Ingesting the 775-page placement guide takes ~9 minutes (table detection on every page).
# 2. Parse and clean them into data/processed/pages/*.jsonl
python scripts/ingest.py
# 3. Split the pages into chunks with citation metadata -> data/processed/chunks/<strategy>-<hash>.jsonl
python scripts/build_chunks.py
# 4. Embed the chunks and build the vector index -> indexes/chroma (collection idx-<hash>;
#    the BM25 index is built in memory at start-up)
python scripts/build_index.py
# 5. Search (retrieval only, no LLM); omit the question for interactive mode
python scripts/search.py "Sınav ücretini hangi bankalara yatırabilirim?" -k 5
# 6. Ask a question: cited answer from the local LLM
#    (Ollama must be running: start the Ollama app or `ollama serve` first)
python scripts/ask.py "ALES eşit ağırlık puanında sözel testin ağırlığı kaç?"
# 7. Start the API + web UI, then open http://127.0.0.1:8000 (API explorer: /docs)
#    The UI streams the answer (stop with the button or Esc), remembers the conversation
#    (follow-up questions), lets you quote part of an answer and opens cited PDF pages in a
#    side panel, scrolled to the cited passage marked in yellow (scrolling works in Chrome's
#    PDF viewer; other viewers open the page). Answers can be copied with their
#    sources; the download button saves the conversation as Markdown.
#    The statistics view (left rail, or http://127.0.0.1:8000/#stats) shows every result in
#    results/ as charts and tables, read from the files on each load: summary, project
#    progression, retrieval and answer runs, experiment matrices, abstention threshold,
#    per-question comparison of up to 4 runs (shareable as #stats&compare=...), question set.
uvicorn app.api:app
# 8. Check the running server against the examples of the user guide (in another terminal):
#    a cited answer from ALES page 26 and a refusal for an off-topic question
python scripts/smoke_test.py
```

Conversations are saved in the browser (localStorage, one list per config) and can be reopened
from the list on the left of the chat.

Each answer shows a **source-support** badge (high / medium / low) from the reranker score of the
best source. It says how well the sources match the question, not whether the answer is right:
on the 148 ÖSYM questions, answers with high support were correct 66% of the time and wrong 7%;
with medium support 37% and 32%; the 6 low-support answers were all partial or wrong (D-036).

**Answer model:** the menu at the top right lists the models installed in Ollama; `ollama pull
<model>` is enough to add one (restart not needed, reload the page). Only the model that writes
the answer changes; the evaluated default (`qwen3.5:4b`) is labelled "varsayılan", others
"deneysel", with their D-037 results as a tooltip. The model is shown under every answer.

**Your own PDF:** click the assistant name at the top of the chat ("ÖSYM Kılavuz Asistanı ▾"),
then drop a PDF into the dialog (or click to choose one). The server extracts, chunks and indexes
it in the background with the same settings as the main config, in its own folder
(`data/uploads/<id>/`, git-ignored) and its own Chroma collection; the main index is not touched.
A 38-page guide is ready in ~6 s on a GPU (E5-large on CPU embeds ~1.4 chunks/s, so a
100-page PDF takes a few minutes there). When it is ready the chat switches to it; the dialog
switches back to the main collection or deletes an upload. Limits: 50 MB, 300 pages, and the PDF
must have a text layer (scanned PDFs are rejected, there is no OCR). Uploads use a general
`document` prompt with the same two-layer refusal (D-034).

### Other documents: MEB biology textbooks

The pipeline is not tied to ÖSYM: `configs/meb_biology.yaml` uses the same settings on three MEB
biology textbooks (grades 9–11) with its own data folders, Chroma collection, prompt variant and
UI texts (`ui:` section), so the ÖSYM index and results are untouched (D-033).
On a 21-question mini set (`data/eval/meb_questions.yaml`) it answers 10 of 16 concept questions
correctly and 6 partially (correct core, an extra unsupported sentence), none wrongly, and refuses
all 5 unanswerable ones; hallucinated sentences 0.11 (docs/experiments.md, Phase 14).

```bash
# PDFs into data/raw/meb/ (see data/README.md), then:
python scripts/ingest.py --config configs/meb_biology.yaml        # ~80 s
python scripts/build_chunks.py --config configs/meb_biology.yaml
python scripts/build_index.py --config configs/meb_biology.yaml   # 1,750 chunks, ~40 s on GPU
python scripts/ask.py --config configs/meb_biology.yaml "Bitkiler kaç tür üremeye sahiptir?"
RAG_CONFIG=configs/meb_biology.yaml uvicorn app.api:app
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
# Layer-1 gate choice with cross-validation, from one answers run made with min_score 0 (D-031)
python scripts/analyze_gate.py --run results/<ts>_final_struct_rerank_nogate_answers
# Another generator on the recorded contexts of a no-gate run (only the LLM differs, D-032)
python scripts/replay_answers.py --config configs/bilge9b_fewshot_v2.yaml --source-run results/<ts>_final_struct_rerank_nogate_answers
# Final report: tables and charts from labelled runs of all phases
python scripts/final_report.py --spec results/final/report_spec.yaml
# Follow-up rewriting with and without the subject guard (D-039)
python scripts/eval_rewrites.py
# Extending the question set: seeded page sample, LLM drafts, human review, merge (D-026)
python scripts/sample_pages.py --out data/eval/drafts/page_sample.yaml
python scripts/accept_drafts.py --drafts data/eval/drafts/batch1.yaml --check-only
```

Experiment configs: `baseline` (dense), `bm25_*` (stemming variants), `hybrid`, `hybrid_k*`
(RRF constant sweep), `rerank_bge` / `rerank_qwen` (hybrid + cross-encoder re-ranking of the top
20), `final` / `final_strict` (titled chunks, deduplicated results; default prompt / strict prompt),
`final_rerank` / `final_struct_rerank` (`final_strict` + bge re-ranking; with structure-aware chunks:
the current default, D-029);
`final_struct_rerank_nogate` (layer 1 off, for the offline gate analysis, D-031), `bilge_embed`
(Bilge-embedding-1B instead of E5-large, D-030), `bilge9b_fewshot` / `bilge9b_fewshot_v2`
(Bilge-9B-base as a few-shot generator, used with `replay_answers.py`, D-032), `gemma3_4b` /
`aya_expanse_8b` (other Ollama generators, also with `replay_answers.py`, D-037);
experiment matrices (chunking, document titles, embedding models, re-ranking, `final_check`) in
`configs/matrix/`. Each is a copy of `baseline.yaml` that differs only in its `retrieval` (and `reranking`)
section. Chunks files and indexes are named after the settings they depend on, so configs with
the same chunking and embedding share them; run `build_chunks.py` and `build_index.py` with
`--config` before evaluating a config with new settings (`run_matrix.py` does this itself).

## Limitations and future work

Known limitations of the final system:
- **Near-miss questions** (another year, a related exam): 21 of 25 unanswerable questions are
  refused; the 4 answered ones are all near misses (e.g. the e-YDS fee answered with the YDS/2 fee).
  Honest "soft refusals" ("2026 scores are not given; in 2025 ...") count as answers in the
  rule-based check.
- **Threshold**: the 0.80 layer-1 threshold refuses 5 colloquial answerable questions, but the
  LLM would answer only one of them correctly; offline, with cross-validation, the gate is
  accuracy-neutral and no other gate does better on held-out questions (D-031). It stays because
  it skips the LLM for clearly off-topic questions.
- **Tables and reasoning**: the 4B model sometimes reads the wrong cell or a similar row, or
  miscalculates (ages, dates), even when the right page is in the context.
- **Multi-hop questions**: programme conditions are numbers ("Bk. 320") explained ~400 pages
  later; the explanation is usually not retrieved (2 of 9 correct).
- **Follow-up rewriting** could replace the subject of a new question with the earlier one
  (YKS → ALES). A rewrite that drops a name the question gives itself (YKS, KTÜ, Hacettepe'de)
  or brings back the earlier exam is now replaced by the question as written (D-039: 4 of 12
  topic switches fixed, no follow-up changed). A follow-up that is only a new name ("Peki
ALES'te?") then asks the earlier question about that name (D-040: 5 of 5 cases).
Carried-over program names are not caught. When
  the rewrite is not a question, the previous question is searched together with the
  follow-up (D-035).
- **Fee tables** of foundation universities have no grid lines and are extracted as fragmented text.
- **Evaluation**: 148 questions from one institution, 83 of them LLM-drafted and human-checked;
  no human labels for the extended-set answers; the LLM judge agrees only moderately with humans.
- **Reproducibility across machines**: with temperature 0 and a fixed seed, the same config gave
  identical retrieval but only 50 of 148 identical answers on another machine and Ollama build;
  compare runs from one machine only (D-030).
- **E5 truncation**: 50 of 12,063 chunks exceed E5's 512-token limit and are embedded truncated.

Future work:
- Compare larger open-source LLMs (`qwen3.5:9b`, `aya-expanse:8b`, …) end to end, with a second
  judge or human labels against self-preference.
- Validation set for the threshold; a code check that the exam, year and university of the
  question appear in the context (near misses) and survive the follow-up rewrite.
- A coordinate-based parser for the fee tables; condition-aware retrieval for multi-hop questions.
- An abstention signal about the answer rather than the retrieval: a reranker-score gate
  separates unanswerable questions better (AUC 0.80) but does not predict harmful answers and
  gains nothing on held-out questions (D-031); the remaining errors are misread tables and near
  misses on a correctly retrieved context.
- Bilge-9B-base runs in 4 bit on the 8 GB GPU but, prompted few-shot, answers 0.15 of the
  questions correctly (qwen3.5:4b 0.48, D-032); an instruction-tuned or Turkish RAG fine-tuned
  Bilge model could be compared with `replay_answers.py`. gemma3:4b and aya-expanse:8b, both
  instruction-tuned, also stay behind qwen3.5:4b (D-037); models larger than 8B do not fit the GPU.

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
docs/                # Architecture, design decisions and experiment log
```

## License

Code is released under the [MIT License](LICENSE). ÖSYM documents are not included and remain the property of ÖSYM.

# Design Decisions

Short records of design decisions and the reasoning behind them.

---

## D-001: pip + `requirements.txt` for dependencies, `pyproject.toml` for tool config

**Date:** 2026-10-11

**Decision:** Dependencies are pinned with `==` in `requirements.txt` and installed with pip into a `.venv`.
`pyproject.toml` holds project metadata and tool settings (ruff, pytest).

**Why:** The simplest setup that anyone (including thesis reviewers) can reproduce with
`pip install -r requirements.txt`. Exact pins keep experiment results reproducible over time.
Poetry / uv were considered; they add a lock file and a resolver but also an extra tool to learn and install.

---

## D-002: Turkish-aware lowercasing

**Date:** 2026-10-11

**Decision:** All case normalization goes through `rag_assistant.utils.text.turkish_lower`
instead of `str.lower()`.

**Why:** `str.lower()` maps `I → i` (should be `ı`) and `İ → i̇` (with a combining dot).
This silently breaks keyword matching (e.g. BM25) on Turkish text. Input is NFC-normalized first
because PDF extraction can produce a decomposed `I + U+0307` for `İ`.

---

## D-003: MIT license

**Date:** 2026-10-11

**Decision:** The code is released under the MIT license.

**Why:** Short, permissive and widely used for academic projects. It covers the code only;
the ÖSYM documents are not part of the repository (see `data/README.md`).

---

## D-004: Default local LLM `qwen3.5:4b` with thinking disabled

**Date:** 2026-10-12

**Decision:** The prototype uses `qwen3.5:4b` via Ollama, with thinking mode turned off for answer generation.
Larger models (e.g. `qwen3.5:9b`, `gemma4:e4b`, `aya-expanse:8b`) are compared in Phase 9.

**Why:** On an 8 GB VRAM GPU (RTX 5050 Laptop) the 4B model runs fully on GPU (~3.1 GB), leaving room for
the embedding and re-ranker models. A smoke test showed that with thinking enabled the model spent its
whole 4096-token context reasoning and never produced an answer (~2m20s). With thinking disabled the same
question was answered in ~2.2s (~70 tokens/s). Without retrieved context the answers contained factual
errors (wrong expansion of the acronym "ÖSYM", invented exams), which motivates grounding answers in documents.

---

## D-005: Citations use the physical PDF page number

**Date:** 2026-10-12

**Decision:** The `page` metadata of every chunk is the 1-based physical page index in the PDF
(the number a PDF viewer shows), not the number printed on the page.

**Why:** Printed numbers are missing on cover/contents pages and are offset from the physical page
(e.g. physical page 6 of the YDS/2 guide is printed as "3"). The physical index is unambiguous and lets
the UI open the PDF directly at the cited page (`file.pdf#page=6`).

---

## D-006: Tables rendered as Markdown only when they pass quality checks

**Date:** 2026-10-12

**Decision:** Tables detected by PyMuPDF `find_tables()` replace the plain-text lines in their area with
a Markdown table, but only if they have at least 2 rows and 2–8 columns, a fully filled header row,
and at most 30% of textual cells repeating their left neighbour. Otherwise the plain text is kept.
Vertically merged cells are filled from the row above. All thresholds live in `configs/*.yaml`.

**Why:** On real grid tables Markdown keeps the row–column relation that plain text loses
(needed for questions such as "the weight of the verbal test in the ALES equal-weight score").
But `find_tables()` also fires on multi-column lists and framed text, where it duplicates cells
and is worse than plain text. See `docs/experiments.md`, Phase 1.

---

## D-007: Baseline chunking: fixed size with overlap, per page, section from TOC

**Date:** 2026-10-12

**Decision:** Pages are split into chunks of at most 1000 characters with ~200 characters of overlap,
breaking at the last paragraph break, line break or space in the second half of the window.
Chunks never span pages. Each chunk is labelled with the section that covers most of it
(last heading before its midpoint). A numbered line counts as a heading only if the document's
table of contents lists the same number with a matching title; appendix titles ("TABLO 3A ...")
also start a section. Chunks whose share of real words is below 0.3 are dropped.

**Why:**
- Per-page chunks keep page citations exact (D-005); the cost is that paragraphs crossing a page
  break are split.
- 1000 characters is expected to stay below the 512-token limit of E5-style encoders; this is an
  estimate to be measured with the real tokenizer in Phase 3.
- Numbered lines are ambiguous ("4. BABA ADI:" on a form, "1. Adaylar ..." in a list); matching
  against the TOC removes these false positives. Without appendix titles, the last numbered
  section ("9") was carried over ~100 appendix pages of the YKS guide.
- A letter-share filter did not catch sample answer sheets ("A B C D E 17 17"); the word-share
  filter separates them cleanly (≤ 0.23 vs ≥ 0.50 for all other chunks).
- Gold sources in the evaluation set will be (document, page), not chunk ids, because chunk ids
  change with the chunking config.

---

## D-008: Baseline embedding model `intfloat/multilingual-e5-large` in fp16

**Date:** 2026-10-12

**Decision:** Chunks and queries are embedded with `intfloat/multilingual-e5-large` via
sentence-transformers, with the `query: ` / `passage: ` prefixes required by the model card,
L2-normalized, in half precision on CUDA. `BAAI/bge-m3` is compared in Phase 9.

**Why:**
- MIT license, 1024-dim vectors, 512-token limit; 560M parameters (~2.2 GB VRAM in fp32), which fits
  next to the 3.1 GB LLM on an 8 GB GPU.
- Measured on our chunks: median 229 tokens, p90 453, 4 of 1640 chunks (0.2%, all dense Markdown
  tables) exceed 512 tokens and lose their tail. 1000-character chunks are therefore compatible.
- fp16 was 3.3x faster than fp32 (109 vs 33 chunks/s on 400 chunks) with a minimum cosine similarity of
  0.99976 between fp32 and fp16 vectors.
- The wrapper adds the prefixes itself and refuses E5 models configured without them.
- PyTorch is installed separately from the CUDA wheel index (`cu130` for the RTX 5050 / Blackwell GPU);
  `requirements.txt` pins `torch==2.14.1`, which the `+cu130` build satisfies.

---

## D-009: Chroma as the baseline vector store, one collection per config

**Date:** 2026-10-12

**Decision:** Chunk embeddings are stored in a local persistent Chroma database (`indexes/chroma`,
git-ignored) with cosine distance (`score = 1 − distance`). Each config gets its own collection named
after the config file, and the index is rebuilt from scratch by `scripts/build_index.py`. The settings
an index depends on (embedding model, passage prefix, chunks file) are stored as collection metadata;
`scripts/search.py` refuses to search an index built with different settings. Chroma telemetry is off.

**Why:** Chroma runs in-process without a server, which keeps the prototype simple. Separate collections
let several configs (e.g. `baseline`, `small_chunks`) coexist for experiments. Storing the index
signature prevents silently querying vectors produced by a different model or prefix — that would
return plausible but wrong results without any error.

---

## D-010: Answer generation via the Ollama REST API with a Turkish grounding prompt

**Date:** 2026-10-12

**Decision:** The LLM is called through `POST /api/chat` with `httpx` (no `ollama` Python package),
non-streaming, `think: false`, `temperature: 0`, `seed: 42`, `num_ctx: 8192`, `num_predict: 512`,
`keep_alive: 30m`. Retrieved chunks are numbered `[1]..[k]` with a source label (document, page,
section); the Turkish system prompt requires citations after every statement, naming the exam,
not generalising rules that belong to another programme, and answering exactly
"Bu bilgi dokümanlarda yer almıyor." when the context is insufficient. Citation markers are
parsed and mapped back to chunks; markers pointing to no chunk are reported. Answers cut off by
`num_predict` are flagged via `done_reason == "length"`.

**Why:** The documentation of the Python package did not cover `think` or the sampling options,
while the REST fields were verified against the running server (0.32.14). Deterministic settings
make experiment runs reproducible. The prompt is Turkish because both the documents and the
expected answers are Turkish; it is data, not code, so the English-only rule for code does not apply.
`keep_alive` avoids an ~8 s model reload after the server's default 5-minute idle timeout.

---

## D-011: Two-layer abstention — conservative score threshold, paraphrase-aware LLM check

**Date:** 2026-10-12

**Decision:** Layer 1 skips the LLM when the best retrieval score is below **0.80**. Layer 2 relies on
the prompt ("write only and exactly: Bu bilgi dokümanlarda yer almıyor.") and on a detector that also
accepts paraphrases: the answer counts as an abstention if it contains the exact sentence or if its
first sentence mentions the documents/context together with a negation ("yer almamaktadır",
"bulunmamaktadır", "belirtilmemiş", ...). Abstentions are always shown as the exact sentence.

**Why:** In a 15-question experiment (8 answerable, 7 unanswerable) the top-1 scores overlap:
answerable 0.843–0.909, unanswerable 0.787–0.871 (e.g. "KPSS 2026 başvuruları" scored 0.871, higher
than the answerable "TYT'de hangi testler var?" at 0.863). A score threshold alone cannot separate
near-miss questions, so it is set low enough to only catch clearly off-topic questions (the weather
question, 0.787) without risking answerable ones. The LLM, on the other hand, recognised all 7
unanswerable questions, but initially used the exact sentence only 2 times out of 7; with a stricter
prompt and the paraphrase detector all 7 were detected. The threshold will be re-calibrated on the
Phase 6 evaluation set.

---

## D-012: FastAPI backend + hand-written web UI instead of Streamlit

**Date:** 2026-10-12

**Decision:** The interface is a FastAPI application (`app/api.py`) exposing `POST /api/ask`,
`GET /api/health` and `GET /pdf/{file}`, plus a static HTML/CSS/JS page. This deviates from the
original plan (Streamlit).

**Why:**
- A JSON API separates the RAG system from its presentation; the evaluation runner (Phase 6) and any
  future client can use the same endpoint.
- Streamlit apps share a recognisable default look and limit layout control; a small static page
  allows a deliberate design (answer next to the cited PDF page) without a frontend framework.
- Models are loaded once at startup; requests are serialised with a lock because the models share one
  GPU; LLM errors are returned as HTTP 503 instead of crashing.
- `/pdf/` serves only files listed in `data/sources.yaml` (no path traversal), inline, so the browser's
  PDF viewer opens the cited page via `#page=N` (see D-005).

**Cost:** one extra step compared with Streamlit and some HTML/CSS/JS to read and maintain.

---

## D-013: Conversation memory by rewriting follow-up questions

**Date:** 2026-10-12

**Decision:** The client keeps the conversation and sends recent turns with each request
(`history` in `POST /api/ask`); the server stays stateless. If a question comes with a history,
the LLM first rewrites it into a standalone question using the last 3 turns (`conversation` section
of the config); this standalone question is used for both retrieval and answer generation and is
shown in the UI ("şöyle anladım: …"). The rewrite prompt contains three examples (context completion,
topic switch, pronoun resolution), and a rewrite that does not end with "?" is discarded in favour of
the original question.

**Why:** The retriever only sees the question text, so passing the history to the answer prompt alone
would still retrieve the wrong chunks for "Peki şu an yapmam gerekenler neler?". A first version
without examples sometimes *answered* the question instead of rewriting it, once inventing a fact
("go to the nearest ALES centre"), which turned a previously correct answer into an abstention. Examples
fixed all three test conversations; the "?" guard makes the worst case equal to having no memory.
Cost: one extra LLM call (~1.2–1.5 s) for follow-up questions only.

**Addendum — quoting (2026-10-12):** the user can select text in an answer and reply to it
("Alıntıla"). The quote is sent as `quote` in `POST /api/ask` and given to the rewrite step
("Alıntılanan metin: …"), with a fourth example in the rewrite prompt; a quote triggers rewriting even
without history. If the rewrite is rejected, the query falls back to `"<question> (Alıntı: <quote>)"`
so the quoted text still reaches retrieval. Tested: «Aday Başvuru Formu» + "Bunu nasıl dolduracağım?"
→ "2026-YKS Aday Başvuru Formu nasıl doldurulur?" (YKS p.17).

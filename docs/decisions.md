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

# Experiments and Findings

Log of experiments and observations, newest phase last.

---

## Phase 1: PDF extraction observations (2026-10-12)

**Corpus:** 5 ÖSYM PDFs, 312 pages (YKS, ALES, YDS/2, YÖK-YKDS guides and the list of application
centres). All pages contain a text layer, so no OCR is needed.

### Text

| Observation | Example | Handling |
|---|---|---|
| Embedded PDF titles are leftovers from Word templates | "PROTOKOL", "2008" | Titles/years come from `data/sources.yaml` |
| Extraction order ≠ visual order | Footer page number is extracted before the body | `get_text(sort=True)` + position-based cleaning |
| Running headers on some documents only | "2026-YDS/2" on 29/31 pages, none in YKS | Remove margin lines repeated on ≥ 50% of pages |
| Printed page number ≠ physical page | YDS/2 physical p.6 is printed "3" | Cite physical page (D-005) |
| Section numbers split from their titles | `"2.1. \nBAŞVURU KOŞULLARI"` | Re-attach numbering tokens (`2.1.`, `a)`) |
| Bullets extracted as Private Use Area chars | `` | Map U+F000–U+F0FF to `•` |

**Bug found:** the first margin-cleaning rule also removed numeric table cells near the page edge
(YKS p.16 exam-centre codes "231", "453" share the key `#` with page numbers). Fixed by removing only
the occurrence closest to the page edge per page (regression test added).

### Tables

`page.find_tables()` was compared with plain text on representative pages:

| Type | Example | `find_tables()` | Plain text |
|---|---|---|---|
| Real grid table | ALES p.26 score weights, p.38 banks; application centres | ✅ Correct rows/columns | ❌ Row–column link lost (`Halkbank ✓ ✓ ✓ –`) |
| Multi-column list | YKS p.16 "Liste 1. Sınav Merkezleri" (3 code/name pairs side by side) | ❌ 20 columns, each cell repeated 3–5× | ✅ Code and name stay adjacent |
| False positive | ALES p.19 framed bullet list, p.37 application form | ❌ Text duplicated across columns | ✅ |

Tables are therefore accepted only if they pass simple quality checks (D-006). Result with the
baseline thresholds:

| Document | Accepted | Rejected |
|---|---|---|
| YKS guide | 85 | 39 |
| ALES guide | 2 (p.26, p.38) | 6 (p.19 ×5, p.37) |
| YDS/2 guide | 1 | 4 |
| YÖK-YKDS guide | 0 | 1 |
| Application centres | 76 | 0 |

### Known issues (open)

- **Vertically merged cells** come out as `None`; they are filled from the row above so each row is
  self-contained. Horizontally merged cells cannot be told apart and may be filled wrongly.
- **Tables spanning several pages** (e.g. YKS "Tablo 4 A") are handled page by page, not merged.
- **Sample answer sheets** (YKS p.27–29) produce long runs of single digits ("0 0 0 …") and a
  meaningless 2-column "table". To be filtered later (low-information chunks).
- `find_tables()` makes ingestion slower (~1 min for 312 pages instead of a few seconds); it can be
  switched off with `ingestion.tables.enabled: false`.
- Alternative parsers (pdfplumber, `pymupdf_layout`) are left for the Phase 9 parser comparison.

---

## Phase 2: Baseline chunking (2026-10-12)

Config: `configs/baseline.yaml` (`fixed_size`, 1000 chars, overlap 200, `min_word_ratio` 0.3).

| Metric | Value |
|---|---|
| Chunks | 1640 |
| Chunk length (chars) | median 909, min 72, max 999 |
| Chunks with a section label | 70% (the YÖK-YKDS guide and the application-centre list have no numbered sections) |
| Dropped as low-information | 15 (all from the YKS sample answer sheets, p.27–29) |

### Observations

- **Section detection** needed three iterations, each driven by real data:
  1. Upper-case rule → false positives on form fields ("4. BABA ADI:"). Replaced by TOC matching.
  2. Wrapped TOC entries without dot leaders were detected as headings on the TOC page (ALES p.3).
     Pages with ≥ 3 TOC lines are now skipped.
  3. Section "9" was carried over the whole YKS appendix (p.49–146). Appendix table/list titles
     are now headings ("Tablo 3A", "Tablo 7B").
- Using the section active at the **chunk start** labelled chunks that begin with a parent heading
  ("2. BAŞVURU" followed by "2.1. BAŞVURU KOŞULLARI") with the parent; the **midpoint** rule fixes this.
- A table can still be split across two chunks; rows stay intact because breaks happen at line ends,
  and merged cells were filled in Phase 1, so each row remains self-contained. The header row is
  only in the first part.
- Pages with two short tables (YKS p.51, Tablo 1C and 1D) get one label only (the one before the midpoint).
- Table-of-contents pages are kept as chunks; they may be retrieved for broad questions and should be
  watched in the Phase 6 evaluation.

---

## Phase 3: Embedding sanity check (2026-10-12)

Four hand-written questions against all 1640 baseline chunks, `multilingual-e5-large`, cosine similarity:

| Question | Top-1 result | Correct? |
|---|---|---|
| ALES eşit ağırlık puanında sözel testin ağırlığı kaç? | ALES p.26, §3.9 (chunk with the weight table) | ✅ |
| Sınav ücretini hangi bankalara yatırabilirim? | ALES p.38 bank table (YDS/2 p.30 second) | ✅ |
| Sınava girerken yanımda hangi kimlik belgeleri olmalı? | YDS/2 p.16, §3.1 | ✅ |
| Kozan'daki ÖSYM başvuru merkezinin adresi nedir? | Generic "başvuru merkezi" text (YKS p.2) | ❌ The application-centre table is not in the top 3 |

Observations:
- Dense retrieval finds the right topic even without shared wording, but fails on an exact lookup of a
  named entity ("Kozan") inside a large table. This is the expected weakness that BM25 / hybrid search
  (Phase 7) should address.
- Scores are compressed into a narrow band (0.84–0.91), as the model card warns (temperature 0.01).
  The failed query's best score (0.843) is lower than the successful ones (0.89–0.91), which hints that
  a score threshold for "I don't know" (Phase 4) is possible but must be calibrated on the evaluation set.
- With vs. without the E5 prefixes, the top-3 results were identical for these 4 queries and scores
  differed by < 0.01. Four queries are not enough to measure the effect; it will be an ablation in Phase 9.

### Index build (baseline)

- 1640 chunks embedded in 23.4 s (70 chunks/s, fp16, batch 32) and stored in Chroma in ~3 s.
- A single search from the command line takes ~0.7 s including the first CUDA call.

### Known issues (open)

- **Section labels at the end of documents:** pages after the last numbered section inherit it,
  e.g. the ALES bank table (p.38) is labelled "§4.5.4 GEÇİCİ ENGELİ OLAN ADAYLAR". Same mechanism as
  the YKS appendix problem fixed in Phase 2, but these back-matter pages have no "Tablo" title.
- **Near-duplicate content across documents:** every guide contains its own bank table and similar
  rules. "Sınav ücretini hangi bankalara yatırabilirim?" returns ALES, YDS/2 and YKS versions with
  almost equal scores. Answers must say which exam they refer to; questions without an exam name are
  ambiguous and should be part of the evaluation set (Phase 6).

---

## Phase 4: First generated answers (2026-10-12)

`qwen3.5:4b`, top-5 dense retrieval, no score threshold. Warm timings: retrieval 0.05–0.6 s,
generation 3–6 s; ~1700–2000 prompt tokens. Both models fit on the GPU (`ollama ps`: 100% GPU,
context 8192).

| Question | Result | Problem type |
|---|---|---|
| ALES eşit ağırlık puanında sözel testin ağırlığı kaç? | ✅ "0,50 [1]", ALES p.26 | After the prompt change the model added an uncited explanation ("eşit performans göstermesini hedefler") — mild hallucination |
| Sınav ücretini hangi bankalara yatırabilirim? | ⚠️ YKS banks listed, but claims the ALES/YDS bank list is "not specified" | **Retrieval/chunking:** the ALES table is in chunk `p038-c01`; only the heading + intro (`c00`) was retrieved |
| YKS'ye başvurmak için hangi şartlar gerekiyor? | ❌ Lists criminal-record and guarantor conditions from p.140 as general YKS requirements | **Wrong context:** p.140 lists requirements of a specific programme in the appendix; the answer is cited but misleading |

A second version of the prompt (rules against generalising other programmes' rules and against
claiming "the guide does not contain X"; max 6–8 sentences) removed the truncation (512 → ~300 tokens)
but did **not** fix the two content errors. Conclusions:

- The cited-but-wrong answer is the most dangerous failure: citations make it look trustworthy.
  The evaluation must check **citation faithfulness**, not only whether a citation exists.
- Both content errors originate in retrieval (missing chunk, misleading chunk). Expected remedies:
  re-ranking (Phase 8), structure-aware chunking that keeps a heading with its table (Phase 9) and
  larger LLMs (Phase 9).
- Further prompt tuning on three questions would overfit; it waits for the evaluation set (Phase 6).

### Abstention experiment (2026-10-12)

8 answerable questions (answer verified in the documents) and 7 unanswerable ones that look related:
past statistics and previous years (the corpus only contains 2026 guides), other exams/universities
and one off-topic question. No score threshold, so every question reached the LLM.

| | Top-1 score range | Run 1: exact-sentence detector | Run 2: stricter prompt + paraphrase detector |
|---|---|---|---|
| Unanswerable (7) | 0.787–0.871 | 2 / 7 detected (the other 5 said "yer almamaktadır" in their own words, with citations) | **7 / 7** abstained |
| Answerable (8) | 0.843–0.909 | 8 / 8 answered | 7 / 8 answered; "Kozan" abstained |

- The LLM did **not** invent answers for any unanswerable question in either run; the failures in run 1
  were in our detection, not in the model.
- "Kozan" is answerable but the application-centre table is never retrieved (Phase 3); abstaining is the
  honest outcome given the retrieved context. In evaluation this counts as a *false abstention* caused
  by retrieval.
- Score distributions overlap, so the layer-1 threshold is conservative (0.80; see D-011).

---

## Phase 5: API latency (2026-10-12)

On Windows, `localhost` is resolved to IPv6 (`::1`) first; servers listening on IPv4 only cause a
~2 s connection delay before the fallback to `127.0.0.1`. This affected **every LLM call**, because the
Ollama host was configured as `http://localhost:11434`.

| Request (warm) | Ollama via `localhost` | Ollama via `127.0.0.1` |
|---|---|---|
| `GET /api/version` (Ollama) | 2.48 s | 0.43 s |
| ALES weight question, end to end through the API | 5.8–8.4 s | **1.9 s** (retrieval 0.07 s, generation 1.8 s) |
| Off-topic question (layer-1 abstention, no LLM) | 2.5 s | 0.07 s |

The generation times reported for Phase 4 (3–6 s) include this delay. The config now uses
`http://127.0.0.1:11434`, and the UI should be opened at `http://127.0.0.1:8000`.

### Conversation memory (2026-10-12)

Three two-turn conversations; the second question depends on the first.

| Conversation | Without memory | Rewrite v1 (rules only) | Rewrite v2 (+3 examples, "?" guard) |
|---|---|---|---|
| "Ortaöğretimi bitirdim, YKS'ye başvurabilir miyim?" → "Peki şu an yapmam gerekenler neler?" | ❌ abstained (no context) | ✅ | ✅ |
| "ALES'te hangi puan türleri var?" → "Bunlardan eşit ağırlıkta sözel testin ağırlığı?" | — | ⚠️ rewrite *answered* the question ("…ağırlığı %50'dir.") | ✅ proper standalone question |
| "ALES'te hangi puan türleri var?" → "Sınava giriş belgemi kaybedersem ne yapmalıyım?" (topic switch) | ✅ | ❌ rewrite invented an answer → abstained | ✅ ("ALES sınavına giriş belgemi kaybedersem…?") |

Follow-up questions cost one extra LLM call: rewrite 1.2–1.5 s. Multi-turn questions should be a
category of the Phase 6 evaluation set.

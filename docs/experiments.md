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

---

## Phase 6: Baseline evaluation (2026-10-17 – 2026-10-18)

Evaluation set: 35 questions (25 answerable: 9 factual, 5 table, 5 list, 3 ambiguous, 3 multi-turn;
10 unanswerable: 7 near-miss, 3 off-topic). Config `baseline`, generator `qwen3.5:4b`.
Runs: `results/20261017-225829_baseline_retrieval`, `results/20261017-230058_baseline_answers`
(answers, both judges, human review, threshold sweep).

### Retrieval (no LLM)

| | n | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|---|---|
| All answerable | 25 | 0.60 | 0.76 | 0.80 | 0.88 | 0.82 | 0.69 |
| table | 5 | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 |
| multi_turn (no rewrite) | 3 | 0.33 | 0.67 | 0.67 | 0.67 | 0.67 | 0.44 |
| ambiguous | 3 | 0.67 | 0.67 | 0.67 | 1.00 | 0.51 | 0.70 |

Mean retrieval latency 46 ms. Not found in the top 10: Kozan and Isparta (exact names in the
76-page application-centre table) and one follow-up without its exam name. The right page is often
retrieved but not first (Hit@1 0.60 vs Hit@10 0.88): a case for re-ranking (Phase 8).

### Answers

| Metric | Rule-based | Judge qwen3.5:9b | Human (blind) |
|---|---|---|---|
| Correct, all 25 answerable | 0.60 (strict) | 0.40 | **0.48** (12/25) |
| Hallucination rate (claim sentences) | – | 0.25 | **0.32** |
| Unanswerable correctly refused | 9/10 (layer 1: 2, layer 2: 7) | | |
| Answerable refused | 3/25 (right page not in top 5 for all three) | | |

Latency: mean 2.9 s, p50 2.7 s, p95 5.1 s; follow-up rewrite +1.2 s. Multi-turn questions: 3/3
correct with rewriting, although retrieval without rewriting found only 2/3.

Rule-based metrics agree with the human correctness label on 77% of the answers: they miss correct
answers with a different Turkish suffix ("Sistemlerdir" vs "Sistemleri") and accept answers that
contain the key fact next to wrong claims.

### Failure types (human-confirmed)

| Question | What happened | Cause |
|---|---|---|
| q002 YDS identity documents | "only the ID card is valid, the identity booklet is not accepted", citing the right page | Generation misreads correct context |
| q013 YKS requirements | Rules of one programme (p.140, retrieved first) presented as general YKS rules | Misleading retrieval + generalisation |
| q016 AYT physics questions | 7 (the TYT value) instead of 14 | Table extracted as plain text, rows lost |
| q029 e-YDS fee (unanswerable) | Answered with the YDS fee | Entity confusion on a near-miss question |
| q022–q024 ambiguous questions | One guide's answer given as the only answer | No handling of ambiguity |

### Judges

See D-016: agreement with the human labels is fair at best (`qwen3.5:9b` kappa 0.26 / 0.27 / 0.36
for sentence label / hallucinated / correctness; `aya-expanse:8b` 0.12 / 0.05 / 0.27). Both judges
mostly miss claims whose words are in the context but whose meaning is not supported by it, which
is the failure type above that matters most.

### Abstention threshold

![Top-1 scores](../results/20261017-230058_baseline_answers/threshold_scores.png)

With rewriting, answerable top-1 scores range 0.830–0.910 and unanswerable 0.786–0.893. The
threshold stays at 0.80 (D-011 addendum).

---

## Phase 7: BM25 and hybrid retrieval (2026-10-18)

Same 35-question set and chunks as Phase 6. Full report with per-question changes:
`results/comparisons/20261018-131522_phase7_first_comparison/comparison.md`.

### Retrieval (25 answerable questions, no rewriting)

| Config | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MRR@10 | ms |
|---|---|---|---|---|---|---|---|
| dense (baseline) | 0.60 | 0.76 | 0.80 | 0.88 | 0.82 | 0.69 | 46 |
| BM25, no stemming | 0.28 | 0.44 | 0.56 | 0.84 | 0.77 | 0.42 | 0.5 |
| BM25, prefix-5 | 0.48 | 0.64 | 0.68 | 0.84 | 0.78 | 0.59 | 0.7 |
| BM25, prefix-5 + titles | 0.40 | 0.72 | 0.76 | 0.84 | 0.80 | 0.57 | 0.9 |
| BM25, Snowball | 0.52 | 0.76 | 0.84 | 0.88 | 0.84 | 0.65 | 1.2 |
| **hybrid RRF (k=60)** | **0.72** | **0.80** | **0.88** | **0.96** | **0.92** | **0.78** | 48 |
| hybrid RRF (k=20) | 0.68 | 0.76 | 0.88 | 0.96 | 0.92 | 0.75 | 43 |
| hybrid RRF (k=10) | 0.72 | 0.80 | 0.88 | 0.96 | 0.92 | 0.79 | 40 |

![Hit@5 by question type](../results/comparisons/20261018-131522_phase7_first_comparison/hit_by_type.png)

- BM25 finds every table question (Kozan, Isparta: rank 1; dense: not in the top 10). Table
  questions need no stemming because the names occur unchanged in the table cells.
- Hybrid vs dense, first relevant chunk in the top 5: gained q009, q015, q023; lost q010 (5 → 6).
  q013 (YKS requirements) now ranks the right page first instead of the p.140 programme rules.
- Kozan is ranked 9 by hybrid: found only by BM25, its RRF score is diluted (D-018).

### Answers (full pipeline, `qwen3.5:4b`)

| Config | Strict acc. (rules) | Answerable refused | Unanswerable refused | Correct (judge) | Halluc. (judge) | Mean s |
|---|---|---|---|---|---|---|
| dense | 0.60 | 0.12 | 9/10 | 0.40 | 0.25 | 2.9 |
| hybrid | 0.64 | 0.08 | 9/10 | 0.52 | 0.20 | 2.9 |

Per question (judge labels) hybrid is better on 8 and worse on 7 questions:
- Better: q013 (no longer presents p.140 rules as general), q029 (no longer answers the e-YDS
  question with the YDS fee), q002, q003, q009, q020, q024, q026.
- Worse: q015 (right page first, but the LLM reads the wrong row of the table), q010 (gives the
  normal application period as the late one), q034 (advice invented from a bank-receipt passage),
  q006, q008, q011, q017, q023.

Conclusion: the retrieval gain is large and clear; the answer gain is small and within the noise
of 25 questions and a judge with kappa ≈ 0.3. With the right pages retrieved more often, the
bottleneck moves to the generator reading the context, tables in particular (Phase 8–9: re-ranking,
structure-aware chunking, larger LLMs). A blind human review of the hybrid answers is prepared
(`results/20261018-131115_hybrid_answers/review.yaml`) and will be added here.

## Phase 8: Re-ranking (2026-10-18)

Hybrid retrieval (D-018) with its top 20 candidates re-scored by a cross-encoder (D-019), same
35-question set and chunks. Full report:
`results/comparisons/20261018-143934_phase8_reranking/comparison.md`.

### Retrieval (25 answerable questions, no rewriting)

| Config | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | ms | GPU memory (loaded / query peak) |
|---|---|---|---|---|---|---|---|
| hybrid | 0.72 | 0.80 | 0.88 | **0.96** | 0.78 | **48** | **1.1 / 1.1 GB** |
| + bge-reranker-v2-m3 | 0.72 | 0.80 | 0.84 | 0.92 | 0.78 | 277 | 2.2 / 2.4 GB |
| + Qwen3-Reranker-0.6B | 0.72 | **0.88** | 0.88 | 0.92 | **0.79** | 873 | 2.2 / 3.7 GB |

- Hybrid Hit@20 is 0.96: the ceiling for re-ranking 20 candidates. Only the order can change, so
  Hit@10 can drop (a relevant chunk moves from rank 9 to rank 15) while Hit@20 cannot.
- Qwen moved q009 from rank 5 to 1 and q023, q026 from 3 to 1; bge changed little.
- Both rerankers pushed q014 (Kozan address, one row of a Markdown table, hybrid rank 9) out of the
  top 10. They preferred guide pages that discuss "başvuru merkezi" in prose (bge top score 0.57
  for an unrelated table, Qwen ≥ 0.99 for six prose chunks).
- GPU memory is PyTorch memory in the evaluation process (embedder + reranker), measured after
  loading and as the peak during queries; the LLM runs in Ollama (qwen3.5:4b: 3.3 GB, fully on the
  GPU, ~4.2 GB used in total). Qwen's peak comes from full-vocabulary logits for 16 pairs per batch.

### Answers (full pipeline, `qwen3.5:4b`, judge `qwen3.5:9b`)

| Config | Strict acc. (rules) | Correct / partial / wrong (judge) | Halluc. (judge) | Unanswerable refused | Mean s |
|---|---|---|---|---|---|
| **hybrid** | 0.64 | **13** / 7 / 3 | **0.20** | **9/10** | **3.1** |
| + bge | 0.72 | 12 / 11 / 1 | 0.27 | 7/10 | 3.9 |
| + Qwen3 | 0.52 | 11 / 11 / 1 | 0.20 | 6/10 | 4.7 |

![Correctness vs. answer time](../results/comparisons/20261018-143934_phase8_reranking/accuracy_vs_latency.png)

- The hybrid run was repeated under the same conditions as the reranker runs: all 35 answers were
  identical to the earlier run (temperature 0, seed 42), so the differences come from the context,
  not from sampling. With 25 questions, one or two labels are still within noise.
- Unanswerable questions answered with re-ranking: q027 (2025 TYT duration), q029 (e-YDS fee),
  q028 (KPSS 2026), q030 (ALES universities). These are near-miss questions; re-ranking puts
  topically matching chunks first and the LLM answers. Example (q028, Qwen): "the documents are
  about YKS and YDS, not KPSS; 2026-YKS applications are 6 February – 2 March …". This "soft refusal"
  is honest, but the rule-based detector counts it as an answer; it follows rule 4 of the system
  prompt ("say whom the information belongs to"). Left for Phase 9 as a prompt variant.
- Extra time: retrieval +0.3 s (bge) / +1.0 s (Qwen), generation +0.5 s because answers on
  re-ranked context are ~25 tokens longer (121 → 147 tokens on answerable questions).

Conclusion: re-ranking is not worth it on this set; hybrid stays the default (D-020).

### Abstention signal: dense cosine vs. reranker score

`scripts/compare_gate_signals.py`, report `results/comparisons/20261018-142245_phase8_gate_signals/`.

| Run | Signal | ROC-AUC | Unanswerable caught without losing an answerable |
|---|---|---|---|
| rerank_bge | dense cosine | 0.72 | 2/10 |
| rerank_bge | reranker | 0.82 | 5/10 |
| rerank_qwen | dense cosine | 0.72 | 3/10 |
| rerank_qwen | reranker | 0.83 | 2/10 |

![Qwen3 reranker scores](../results/comparisons/20261018-142245_phase8_gate_signals/rerank_qwen_reranker.png)

- Reranker scores are bimodal (near 0 or near 1), cosine scores sit in a narrow 0.78–0.91 band.
- The low answerable scores are q014 (relevant chunk not retrieved) and q026, a multi-turn
  follow-up evaluated without rewriting, so it is a measurement artefact.
- The near-miss unanswerable questions (q027–q030, q004, q034) score 0.85–1.0: no threshold on
  the reranker score catches them. The gate stays on the dense cosine (D-020).
- The dense cosine rows differ (2/10 vs 3/10) although both runs use the same embedder and chunks:
  HNSW missed the best chunk of q035 in one index. Fixed with `ef_search` = 500 (D-021).

## Phase 9: Experiment matrix (2026-10-18 – )

### 9.1 Matrix runner check

`scripts/run_matrix.py --matrix configs/matrix/phase8_check.yaml` (3 retrieval strategies × no
reranker / bge / Qwen3, 9 configs, ~5 minutes including one chunking and one index build):
`results/matrix/20261018-150447_phase8_check/matrix.md`.

| config | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MRR@10 | ms |
|---|---|---|---|---|---|---|---|
| dense | 0.60 | 0.76 | 0.84 | 0.92 | 0.86 | 0.70 | 53 |
| dense + bge | 0.72 | 0.80 | 0.84 | 0.92 | 0.88 | 0.78 | 271 |
| dense + Qwen3 | 0.72 | 0.88 | 0.88 | 0.92 | 0.88 | 0.80 | 853 |
| BM25 | 0.52 | 0.76 | 0.84 | 0.88 | 0.84 | 0.65 | 1 |
| BM25 + bge | 0.68 | 0.80 | 0.84 | 0.88 | 0.87 | 0.75 | 235 |
| BM25 + Qwen3 | 0.64 | 0.84 | 0.84 | 0.88 | 0.87 | 0.73 | 836 |
| hybrid | 0.72 | 0.80 | 0.88 | 0.96 | 0.92 | 0.78 | 54 |
| hybrid + bge | 0.72 | 0.80 | 0.84 | 0.92 | 0.91 | 0.78 | 276 |
| hybrid + Qwen3 | 0.72 | 0.88 | 0.88 | 0.92 | 0.90 | 0.79 | 871 |

- The six configs evaluated before (BM25, hybrid, hybrid + bge, hybrid + Qwen3) reproduce their
  Phase 7–8 numbers exactly. Dense differs from Phase 7 because of the HNSW fix (D-021 addendum).
- New combinations: re-ranking helps dense and BM25 at the top (Hit@1 0.60 → 0.72 and
  0.52 → 0.68) but cannot add chunks, so Hit@10 stays at the first-stage level. Hybrid without
  re-ranking still has the best Hit@5, Hit@10 and Recall@10 at the lowest cost.

### 9.2 Chunking strategies

`scripts/run_matrix.py --matrix configs/matrix/chunking.yaml`:
`results/matrix/20261018-152959_chunking/matrix.md` (D-023).

| chunking | retrieval | chunks | median chars | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|---|
| fixed (1000/200) | dense | 1640 | 909 | 0.60 | 0.76 | 0.84 | 0.92 | 0.86 | 0.70 |
| fixed (1000/200) | hybrid | 1640 | 909 | **0.72** | 0.80 | **0.88** | **0.96** | 0.92 | **0.78** |
| structure | dense | 1521 | 871 | 0.48 | 0.76 | 0.84 | 0.88 | 0.84 | 0.63 |
| structure | hybrid | 1521 | 871 | 0.56 | 0.76 | 0.84 | **0.96** | 0.92 | 0.68 |
| structure + section heading | dense | 1521 | 889 | 0.40 | 0.72 | 0.80 | 0.92 | 0.88 | 0.57 |
| structure + section heading | hybrid | 1521 | 889 | 0.64 | 0.84 | 0.84 | **0.96** | **0.93** | 0.75 |
| semantic | dense | 1560 | 856 | 0.52 | 0.72 | 0.80 | 0.92 | 0.86 | 0.65 |
| semantic | hybrid | 1560 | 856 | 0.56 | **0.88** | **0.88** | **0.96** | **0.93** | 0.70 |

Inspection (ALES guide p.6, application centres p.1):
- Fixed-size chunks start mid-sentence ("sonuçlardan aday sorumlu olacaktır …") and repeat
  article 1.12 in two chunks because of the overlap; table chunks 2–4 of the address list start
  in the middle of a row without the header. Structure and semantic chunks start at an article
  ("1.13.") or with the repeated header "| İL | AD | ADRES |".
- Semantic chunking ignores headings: "2. BAŞVURU" ended up in the chunk of articles 1.13–1.16.
- Remaining short structure chunks are mostly a table title at the top of a page followed by a
  table that fills a chunk on its own ("Tablo 7 A …"); `prepend_section` puts that title on
  every piece of the table (31 → 12 chunks under 100 characters).

Per question (hybrid): structure-based chunking gains q002, q009, q010, q023 (first relevant
chunk moves up) and loses q016, q017, q019, q020, q021, q026. q017, q019 and q021 are guide
confusions: the same section exists in the YDS, ALES and YKS guides with nearly the same text.

#### Document title in front of the chunk (`prepend_title`)

`results/matrix/20261018-153922_chunking_title/matrix.md`:

| chunking | dense Hit@1 / MRR | BM25 Hit@1 / MRR | hybrid Hit@1 / Hit@5 / MRR |
|---|---|---|---|
| fixed | 0.60 / 0.70 | 0.52 / 0.65 | 0.72 / 0.88 / 0.78 |
| fixed + title | 0.64 / 0.74 | 0.52 / 0.64 | **0.76 / 0.96 / 0.82** |
| structure + heading | 0.40 / 0.57 | 0.52 / 0.64 | 0.64 / 0.84 / 0.75 |
| structure + heading + title | 0.64 / 0.73 | 0.56 / 0.66 | 0.64 / 0.92 / 0.76 |

The title helps dense retrieval tell the exam guides apart and lets q014 (Kozan) match the
"ÖSYM Başvuru Merkezleri" document (rank 9 → 2). Gate scores barely move (answerable minimum
0.807 → 0.799), but one answerable question would now be refused by layer 1 at 0.80 (D-023
addendum).

### 9.3 Embedding models

`results/matrix/20261018-155643_embedding/matrix.md` (D-024). Model check on the GPU (fp16):

| model | max tokens | longest chunk (tokens) | indexing speed | GPU peak | cosine: relevant / unrelated |
|---|---|---|---|---|---|
| intfloat/multilingual-e5-large | 512 | 320 | 112 chunks/s | 2.6 GB | 0.86 / 0.75–0.76 |
| ytu-ce-cosmos/turkish-e5-large | 512 | 318 | 115 chunks/s | 2.7 GB | 0.77 / 0.27–0.32 |
| BAAI/bge-m3 | 8192 | 318 | 118 chunks/s | 2.7 GB | 0.76 / 0.38–0.39 |
| Qwen/Qwen3-Embedding-0.6B | 32768 | 455 | 29 chunks/s | 5.2 GB | 0.83 / 0.23–0.28 |

Retrieval (25 answerable questions):

| embedding | chunks | dense Hit@1 / Hit@5 / MRR | hybrid Hit@1 / Hit@3 / Hit@5 / Hit@10 / MRR | hybrid ms |
|---|---|---|---|---|
| E5-large | fixed | 0.60 / 0.84 / 0.70 | 0.72 / 0.80 / 0.88 / 0.96 / 0.78 | 41 |
| E5-large | fixed + title | 0.64 / 0.88 / 0.74 | 0.76 / 0.84 / **0.96** / 0.96 / 0.82 | 42 |
| Turkish-E5-large | fixed | 0.44 / 0.92 / 0.62 | 0.72 / 0.80 / 0.88 / 0.92 / 0.78 | 49 |
| Turkish-E5-large | fixed + title | 0.60 / 0.80 / 0.69 | **0.80** / 0.88 / 0.92 / 0.96 / **0.85** | 46 |
| BGE-M3 | fixed | 0.68 / 0.84 / 0.74 | 0.64 / 0.80 / 0.88 / 0.96 / 0.74 | 43 |
| BGE-M3 | fixed + title | 0.52 / 0.92 / 0.68 | 0.76 / 0.88 / 0.92 / 0.96 / 0.83 | 42 |
| Qwen3-Embedding-0.6B | fixed | 0.52 / 0.76 / 0.64 | 0.56 / 0.76 / 0.84 / 0.92 / 0.68 | 90 |
| Qwen3-Embedding-0.6B | fixed + title | 0.68 / **0.96** / 0.77 | 0.76 / **0.92** / **0.96** / **1.00** / **0.85** | 96 |

- Per question against E5-large + title + hybrid: Turkish-E5 better on q014, q019, worse on q008,
  q013; Qwen3 better on q013, q014, q019, q025, q026, worse on q002, q024.
- Dense-only results swing more between models than hybrid ones: BM25 evens out the dense errors.

### 9.4 The 775-page placement guide

Ingestion with records for programme tables (D-025): 22,739 programme rows, 14,466 chunks in total
(1,640 before). Same embedding matrix on the 35-question set, before → after
(`results/matrix/20261018-165724_embedding/matrix.md`):

| config | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | ms |
|---|---|---|---|---|---|---|
| E5-large, fixed, dense | 0.60 → 0.60 | 0.76 → 0.76 | 0.84 → 0.84 | 0.92 → 0.92 | 0.70 → 0.70 | 40 → 41 |
| E5-large, fixed, hybrid | 0.72 → 0.56 | 0.80 → 0.80 | 0.88 → 0.88 | 0.96 → 0.92 | 0.78 → 0.68 | 41 → 51 |
| **E5-large, title, hybrid** | **0.76 → 0.76** | 0.84 → 0.84 | **0.96 → 0.96** | 0.96 → 0.96 | **0.82 → 0.82** | 42 → 54 |
| Turkish-E5, title, hybrid | 0.80 → 0.76 | 0.88 → 0.88 | 0.92 → 0.92 | 0.96 → 0.96 | 0.85 → 0.82 | 46 → 56 |
| BGE-M3, title, hybrid | 0.76 → 0.72 | 0.88 → 0.88 | 0.92 → 0.92 | 0.96 → 0.96 | 0.83 → 0.80 | 42 → 52 |
| Qwen3-Embedding, title, hybrid | 0.76 → 0.72 | 0.92 → 0.84 | 0.96 → 0.88 | 1.00 → 0.96 | 0.85 → 0.80 | 96 → 104 |
| BM25 (Snowball) alone | 0.52 → 0.52 | 0.76 → 0.72 | 0.84 → 0.76 | 0.88 → 0.80 | 0.65 → 0.62 | |

The 35 questions do not ask about the new guide; this measures robustness to a 9× larger corpus
of distracting records. Questions about the guide are added in Phase 9.5.

### 9.6 (short version) Deduplication, strict prompt, end-to-end check of the finalist

The long parts of Phase 9 were postponed (see "Postponed work" below). Done instead: result
deduplication, a strict variant of the system prompt and an end-to-end comparison of the current
default and the retrieval finalist on the corpus with the placement guide (D-027):

| config | strict acc. (rules) | correct / partial / wrong (judge) | halluc. | citation faithfulness | unanswerable refused | s |
|---|---|---|---|---|---|---|
| hybrid | 0.68 | 11 / 11 / 2 | 0.24 | 0.65 | 6/10 | 3.2 |
| final (titles + dedup) | 0.64 | 12 / 9 / 3 | 0.22 | 0.77 | 7/10 | 3.6 |
| final + strict prompt | 0.72 | 14 / 8 / 2 | 0.21 | 0.80 | 7/10 | 3.5 |

- With the placement guide, the old default refuses only 6 of 10 unanswerable questions (9/10
  before): the guide's records give near-miss questions relevant-looking context.
- The strict prompt did not change which questions are refused but gave more correct and better
  cited answers.

### Postponed work (Phase 9)

| Item | Why postponed | Prepared |
|---|---|---|
| ~~Review and merge of 83 drafted questions; ~25 free questions~~ | done 2026-11: 83 drafts + 30 free questions merged (148 questions) | `data/eval/drafts/`, `scripts/accept_drafts.py` (D-026) |
| ~~Re-running the chunking, embedding and reranker matrices on the extended set~~ | done 2026-11 / 2026-12, see "Phase 9.5–9.6" below | matrix files in `configs/matrix/` |
| LLM comparison (`qwen3.5:4b`, `qwen3.5:9b`, `aya-expanse:8b`) and stage B for the finalists | ~15 min per config with judge; the judge is itself `qwen3.5:9b` (self-preference) | `scripts/eval_answers.py`, `judge_answers.py`, `compare_runs.py` |
| Fee tables of foundation universities (no grid lines) | needs a coordinate-based parser | known limitation, D-025 |
| Multi-hop condition questions ("Bk. 144") | needs query expansion by condition number or linking records to conditions | 9 drafted multi-hop questions tagged `multi_hop` |

## Phase 10: Final results (2026-10-18)

Report: `results/final/20261018-190117_final/report.md`, built by
`scripts/final_report.py --spec results/final/report_spec.yaml` from runs of all phases.

![Retrieval by step](../results/final/20261018-190117_final/retrieval_progression.png)

![Correctness vs. answer time](../results/final/20261018-190117_final/accuracy_vs_latency.png)

Summary on the 35-question set:
- Retrieval: dense Hit@1 0.60 / MRR 0.70 → hybrid 0.72 / 0.78 (Phase 7) → titled chunks 0.76 /
  0.82 (Phase 9). The titled hybrid keeps these values after adding the 775-page guide, while plain
  hybrid falls to 0.56 / 0.68 (BM25 statistics, D-025).
- Answers: judge-correct answers 0.40 (dense, Phase 6) → 0.52 (hybrid, Phase 7) → 0.56 (final,
  with the 9× larger corpus); hallucinated sentences 0.25 → 0.20 → 0.21; mean time 2.9–3.6 s on an
  8 GB laptop GPU.
- Re-ranking (Phase 8) and structure-aware or semantic chunking (Phase 9) did not pay off on this
  set; reranking cost 0.3–1.0 s per question.
- Abstention remains the weakest point: 9/10 unanswerable questions refused on the five guides,
  7/10 with the placement guide; near-miss questions (another year, a related exam) are the
  hardest, and the rule-based check cannot recognise honest "soft refusals".

## Phase 9.5–9.6: Extended question set (2026-11-07 – 2026-12-08)

Set: 148 questions (123 answerable, 25 unanswerable): the 35 original questions, 83 reviewed drafts
from a seeded page sample and 30 freely written questions (typos, colloquial, no Turkish
characters). 47 answerable questions are about the 775-page placement guide (`big_guide` tag).
Matrices are sliced by that tag (`run_matrix.py --by-tag big_guide`).

### Retrieval (123 answerable questions)

`results/matrix/20261107-*` (chunking, embedding, re-ranking) and
`results/matrix/20261208-172842_final_check`:

| config | Hit@1 | Hit@5 | Hit@10 | MRR@10 | ms |
|---|---|---|---|---|---|
| dense (fixed) | 0.36 | 0.63 | 0.78 | 0.48 | 47 |
| BM25 (fixed) | 0.41 | 0.64 | 0.72 | 0.51 | 12 |
| hybrid (fixed) | 0.47 | 0.75 | 0.80 | 0.58 | 56 |
| hybrid, fixed + title (+ dedup) | 0.50 | 0.76 | 0.79 | 0.59 | 72 |
| hybrid, structure + title | 0.54 | 0.77 | **0.85** | 0.64 | 70 |
| hybrid + bge (fixed) | 0.58 | 0.78 | 0.84 | 0.68 | 347 |
| hybrid + Qwen3 reranker (fixed) | 0.50 | 0.75 | 0.80 | 0.60 | 1142 |
| hybrid + bge, fixed + title | 0.63 | 0.81 | 0.82 | 0.71 | 353 |
| **hybrid + bge, structure + title** | **0.67** | **0.83** | **0.85** | **0.74** | 335 |

- All absolute values are much lower than on the 35 questions (table rows of the placement guide,
  colloquial questions), but the order of hybrid > dense and title > no title holds.
- Unlike the 35-question set, bge re-ranking and structure-aware chunks are clear gains; Qwen3
  reranker is behind bge and 3× slower.
- Embeddings (fixed + title, hybrid): E5-large 0.50 / 0.76 / 0.59 (Hit@1 / Hit@5 / MRR),
  Turkish-E5 0.50 / 0.76 / 0.60, BGE-M3 0.43 / 0.73 / 0.56, Qwen3-Embedding 0.52 / 0.76 / 0.62
  (121 ms). Dense only, Qwen3-Embedding is best (Hit@1 0.46 vs 0.35); hybrid evens it out.
  E5-large stays.

### Answers (full pipeline, `qwen3.5:4b`, strict prompt, judge `qwen3.5:9b`)

Runs `results/20261208-*_{baseline,final_strict,final_rerank,final_struct_rerank}_answers`:

| config | gold page in context | strict acc. | correct / partial / wrong (judge) | correct share | halluc. | answers w/ halluc. | citation faithf. | false refusals | unanswerable refused | s |
|---|---|---|---|---|---|---|---|---|---|---|
| dense (baseline) | 0.67 | 0.28 | 43 / 36 / 11 | 0.35 | 0.23 | 0.54 | 0.76 | 33 | 22/25 | 3.4 |
| final_strict | 0.77 | 0.36 | 49 / 33 / 15 | 0.40 | 0.24 | 0.50 | 0.75 | 26 | 21/25 | 3.2 |
| final_strict + bge | 0.83 | **0.42** | 49 / 37 / 13 | 0.40 | 0.23 | 0.51 | 0.74 | **24** | 20/25 | 3.5 |
| **structure + title + bge** | **0.85** | 0.38 | **67** / 21 / 9 | **0.54** | **0.16** | **0.35** | **0.81** | 26 | 21/25 | 3.6 |

- New default: `configs/final_struct_rerank.yaml` (D-029). Placement-guide questions remain the
  hardest: strict accuracy 0.26 vs 0.46 on the others; programme-row questions 16/32 correct,
  10 refused; multi-hop condition questions 2/9 correct.
- Rules vs judge: the judge moved 29 questions to "correct" for the structure config; reading
  them showed real gains (answers that use the section heading in the context) and some judge
  noise.

### Abstention

- Final config: 21/25 unanswerable refused (layer 1: 6, layer 2: 15). Answered: q029 (e-YDS fee →
  YDS/2 fee), q031 (2026 minimum score → 2025 score, stated as 2025: honest soft refusal), q063
  (colloquial KPSS question), q139 (second-shift fees).
- False refusals: 26 (layer 1: 5, layer 2: 21); in 13 of them the gold page was not in the
  context (retrieval failure, refusing is the honest outcome), in 13 it was (mostly similar
  programme rows: the strict prompt refuses inexact matches).
- Threshold sweep on the final run (answerable lost / unanswerable caught by layer 1): 0.78 → 1 / 1,
  0.79 → 1 / 4, **0.80 → 5 / 6**, 0.81 → 9 / 7. The 5 losses at 0.80 are colloquial questions
  without Turkish characters ("tyt ile ayt ayni gun mu"). 0.79 looks better but was measured on
  the test set; not changed (D-029).

### Error types (final config, judge "incorrect" and UI check)

| type | example |
|---|---|
| table read wrongly | AYT physics questions 7 instead of 14; a bank's ATM column |
| wrong value of a record | distance-learning programme quota 7 instead of 100 |
| multi-hop condition | "Bk. 320" explained ~400 pages later, not retrieved → wrong "yes" |
| reasoning | born 1993 judged eligible for the "over 34" women's quota |
| near-miss answered | e-YDS fee answered with the YDS/2 fee |
| follow-up rewrite changed the entity | after a YKS conversation, "2026 KPSS başvuruları ne zaman başlıyor?" was rewritten to "2026 YKS …" (UI check); the same question in a new chat is refused correctly |

---

## Phase 11: Bilge-embedding-1B (2026-12-13)

TÜBİTAK BİLGEM released the Bilge model family on 2026-12-11. `BILGEM-AI/Bilge-embedding-1B`
(1.3B, bidirectional Llama, 2048 dimensions, 8192 tokens, Turkish tokenizer) is compared with
E5-large in the final configuration: `configs/bilge_embed.yaml` differs from
`final_struct_rerank.yaml` only in the `embedding` section (and layer 1, see below). Same chunks
(`structure-05ea2bc5d5.jsonl`, 12,063 chunks). Machine: Ubuntu 22.04, RTX 5050 Laptop 8 GB.
Decision: D-030.

### Smoke test (no repo changes)

- Prompt strings (`query_prefix` / `passage_prefix`) give vectors identical to the model's own
  prompts (max difference 0). bf16 vs fp16: no NaN, cosine ≥ 0.9964 → `bf16`.
- Tokens per chunk: Bilge mean 275 / max 426, E5 mean 352 / max 563 (Bilge needs 22 % fewer
  tokens). **50 chunks exceed E5's 512-token limit** and are truncated in the E5 index; none is
  truncated with Bilge.
- Speed 18 chunks/s (full index 12 min). Weights 2.4 GB on the GPU.
- Small documents only (1,521 chunks, 69 answerable questions), dense only: Bilge Hit@5 0.71 /
  MRR 0.53, E5 0.75 / 0.63.

### Retrieval (123 answerable questions)

`results/20261213-195915_final_struct_rerank_retrieval`, `results/20261213-200036_bilge_embed_retrieval`:

| embedding | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | GPU peak |
|---|---|---|---|---|---|---|
| E5-large | **0.675** | 0.789 | 0.829 | **0.854** | **0.741** | 2.4 GB |
| Bilge-embedding-1B | 0.650 | **0.829** | 0.829 | 0.846 | 0.734 | 3.7 GB |

By type (Hit@5, E5 / Bilge): factual 0.79 / 0.77, table 0.90 / 0.92, list 0.89 / 1.00,
ambiguous 0.75 / 0.63, multi-turn 0.57 / 0.57. Rank changes within the top 5: E5 better on 6
questions (5 of them colloquial without Turkish characters, e.g. "tyt ile ayt ayni gun mu"),
Bilge better on 5 (4 formal table/list questions).

### Answers (full pipeline, `qwen3.5:4b`, judge `qwen3.5:9b`)

| run | strict acc. | key facts | false refusals | cited gold | correct (judge) | correct of answered | halluc. | citation faithf. | unanswerable refused | s |
|---|---|---|---|---|---|---|---|---|---|---|
| E5, 2026-12-08 (original Windows PC) | 0.38 | 0.45 | 26 | 0.87 | 0.54 | 0.69 | 0.16 | 0.81 | 21/25 | 3.6 |
| E5, 2026-12-13 (this machine) | 0.37 | 0.45 | 24 | 0.88 | 0.48 | 0.60 | 0.18 | 0.79 | 21/25 | 5.0 |
| Bilge, 2026-12-13 (this machine) | 0.41 | 0.49 | 18 | 0.90 | 0.53 | 0.62 | 0.17 | 0.82 | 21/25 | 11.5 |

Runs: `results/20261208-175219_final_struct_rerank_answers`,
`results/20261213-210012_final_struct_rerank_answers`, `results/20261213-203113_bilge_embed_answers`.

- **Significance:** Bilge vs E5 on this machine, McNemar on per-question outcomes: strict 9 vs 4
  questions (p = 0.27), judge "correct" 16 vs 10 (p = 0.33). Not significant.
- **Environment noise:** the same E5 config on two machines retrieves identical lists for 143 of
  148 questions, but only 50 answers are identical (different Ollama build and GPU; temperature 0
  and seed 42 do not make generation portable). Judge "correct" changes on 26 questions
  (9 vs 17, p = 0.17), as many as between E5 and Bilge. Comparisons must use runs from one machine.
- **Latency:** with Bilge, embedder + reranker + LLM exceed 8 GB and Ollama runs 33 % of
  `qwen3.5:4b` on the CPU (generation 11.0 s vs 4.8 s). E5 leaves the LLM 100 % on the GPU.

### Abstention (layer 1)

Top-1 dense cosine, answerable vs unanswerable (`calibrate_threshold.py --start 0.22 --step 0.02`
and `results/comparisons/*_phase11_gate_signals`):

| signal | AUC | loss-free threshold | unanswerable caught |
|---|---|---|---|
| E5 dense cosine | 0.68–0.70 | 0.77 | 0/25 (6/25 at 0.80, losing 5 answerable) |
| Bilge dense cosine | 0.58–0.60 | 0.24 | 1/25 (margin 0.004) |
| bge reranker score (both) | **0.77** | 0.00 | 0/25 |

Clearly off-topic questions (weather, capital city, recipe, football, Python, Bitcoin): E5
0.74–0.79 (all refused at 0.80), Bilge 0.20–0.40 (overlapping the answerable minimum 0.24).
Near misses: "KPSS 2026 başvuruları" E5 0.87 / Bilge 0.55, "Ehliyet sınavı kaç soru?" 0.82 / 0.48.
The Bilge config therefore runs without layer 1; the prompt refused 21 of 25 unanswerable
questions, as many as E5 with both layers.

---

## Phase 12: Choosing the layer-1 gate offline (2026-12-14)

Question: is the reranker score (or a combination with the dense cosine) a better layer-1
signal than the dense cosine? Decision: D-031 (no change).

### Setup

- Answer records now store the ranking score of every retrieved chunk (`scores`; the reranker
  score with re-ranking on) next to the dense gate score (`top_score`).
- `results/20261213-221132_final_struct_rerank_nogate_answers`: final config with
  `min_score: 0` (layer 1 off), judge `qwen3.5:9b`. Without layer 1 the LLM still refused 21/25
  unanswerable questions, including all 6 the 0.80 gate refuses.
- Validity of the offline simulation: the 137 questions that pass the 0.80 gate have identical
  answers in the gated run (`20261213-210012`) and the no-gate run, and identical answers got
  identical judge verdicts (103/103). On one machine, generation and judge are deterministic.
- `scripts/analyze_gate.py`: utility +1 correct / 0 refused or partial / -1 wrong or answered
  although unanswerable; stratified 5-fold CV × 50 repeats (seed 42). Report:
  `results/comparisons/20261214-104810_phase12_gate/gate_analysis.md`.

### Results

| gate | held-out utility | gain vs none | repeats with gain | refused (mean) | in-sample |
|---|---|---|---|---|---|
| none | +46.0 | – | – | 0 | +46 |
| dense ≥ 0.80 (current) | +46.0 | ±0 | – | 11 | +46 |
| dense, fitted | +43.2 | -2.8 [-4, -1] | 0 % | 22.5 | +47 |
| rerank, fitted | +45.8 | -0.2 [-3, +2] | 32 % | 33.0 | +49 |
| dense OR rerank | +44.6 | -1.4 [-4, +2] | 16 % | 35.1 | +48 |
| logistic (dense + logit rerank) | +44.3 | -1.7 [-5, 0] | 0 % | 8.1 | +47 |

With partially correct answers scored -1 (baseline +16): rerank fitted +23.4 (gain +7.4
[+4, +10], 100 % of repeats, 61 questions refused), dense fitted +19.2, OR +22.1, logistic +11.1.

### Why the reranker does not help

| signal | AUC answerable vs unanswerable | AUC harmless vs harmful answer |
|---|---|---|
| dense cosine | 0.695 | 0.491 |
| reranker score | 0.795 | 0.534 |

The 14 harmful answers: 10 wrong answers to answerable questions and 4 answered unanswerable
questions (q029 e-YDS fee, q031 2026 minimum score, q063 KPSS, q139 second-shift fees). Their
reranker scores range from 0.12 to 0.995; 7 are above 0.9 (right context, table misread or near
miss). Layer 2 already handles the cases a retrieval score can see.

## Phase 13: Bilge-9B-base as the generator, few-shot (2026-12-14)

Question: can TÜBİTAK BİLGEM's Turkish base model replace `qwen3.5:4b` as the generator when it
is prompted with worked examples? Decision: D-032 (no).

### Setup

- Model: `BILGEM-AI/Bilge-9B-base` at commit `80a1afc`, transformers 5.24.1, bitsandbytes 0.51.0
  NF4 4-bit with bf16 compute; input embeddings in RAM (`embeddings_on_cpu`, identical outputs).
  GPU memory 5.3 GiB static, 6.2 GiB for the longest prompt (3.6k tokens), RTX 8 GB.
- Prompt: `generation/fewshot.py`; header + worked examples + real context and question +
  `Cevap:`. Example chunks: not gold pages, not retrieved for any question in the no-gate run.
  - v1 (`configs/bilge9b_fewshot.yaml`): 3 examples (2 cited answers, refusal last).
  - v2 (`configs/bilge9b_fewshot_v2.yaml`): 5 examples (4 cited answers, two of them tables,
    refusal in the middle) and a stop on a repeated 80-character span.
- Replay of `results/20261213-221132_final_struct_rerank_nogate_answers` (same chunks, scores
  and rewritten questions; layer 1 at 0.80 on the recorded dense scores). Reference:
  `results/20261213-210012_final_struct_rerank_answers` (qwen3.5:4b, same contexts and layer-1
  decisions). Judge `qwen3.5:9b` for all three.
- Smoke test (6 questions) before the full runs: the plain completion of "Türkiye'nin
  başkenti" continues as a news text; with one example the model answered but rarely cited.

### Results

Runs: `results/20261214-113215_bilge9b_fewshot_answers` (v1),
`results/20261214-131909_bilge9b_fewshot_v2_answers` (v2); comparison:
`results/comparisons/*_phase13_bilge9b/comparison.md`.

| generator | correct (judge) | answered: correct | halluc. sentences | answers with halluc. | cited sentences supported | strict acc. | key facts | answerable refused | unanswerable refused | mean s |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b | 0.48 | 0.60 | 0.18 | 0.43 | 0.79 | 0.37 | 0.45 | 0.20 | 21/25 | 5.0 |
| Bilge v1 | 0.15 | 0.39 | 0.55 | 0.52 | 0.42 | 0.05 | 0.19 | 0.60 | 24/25 | 5.0 |
| Bilge v2 | 0.15 | 0.23 | 0.43 | 0.69 | 0.22 | 0.08 | 0.24 | 0.34 | 19/25 | 6.0 |

Correct by question type (judge): table 23 / 3 / 3 of 51, factual 24 / 9 / 11 of 48, list
4 / 2 / 3 of 9, multi-turn 4 / 3 / 1 of 7, ambiguous 4 / 2 / 1 of 8 (qwen / v1 / v2).

### Observations

- v1 refused 69 answerable questions itself (plus 5 by layer 1), 23 of which qwen answered with
  all key facts: the short refusal of the last example is the easiest continuation.
- v1 looped until the 512-token limit in 7 answers (e.g. "Kimlik Kartı'nın aslı, ..."); v2's
  repetition stop cut 6 loops and no answer hit the limit.
- v2 answered 32 more answerable questions, but none of them correctly on balance: correct
  answers stayed at 19, wrong ones went from 21 to 41, and 6 unanswerable questions were answered
  (v1: 1). More examples taught the format (66 of 87 answers cite a source) but not faithful
  reading: many cited sentences contradict the cited chunk.
- Tables are where the base model fails most (3 of 51), the question type qwen handles almost
  as well as prose.
- First v2 attempt ran out of GPU memory at a 3.6k-token prompt (KV cache ≈ 147 KB per token on
  top of 6.35 GiB weights); moving the embedding table to RAM fixed it without changing outputs
  (v1 replay of 4 questions reproduced token for token).

## Phase 14: MEB biology textbooks, a second document set (2026-12-14)

**Setup:** `configs/meb_biology.yaml` (D-033): the default configuration (structure-aware chunks,
hybrid + bge reranker, qwen3.5:4b, layer-1 threshold 0.80) on three MEB biology textbooks
(grades 9–11, 615 pages, 1,750 chunks) with the `textbook` prompt. Mini set
`data/eval/meb_questions.yaml`: 21 questions, 16 answerable (10 factual, 4 list, 2 multi-turn)
and 5 near-miss unanswerable; 4 written as format examples, 17 drafted by an LLM from verbatim
evidence and accepted in review (`data/eval/drafts/meb_batch1.yaml`). Judge: qwen3.5:9b.

Runs: `results/20261214-170511_meb_biology_retrieval`, `results/20261214-170728_meb_biology_answers`.

| metric | MEB biology (21 q) | ÖSYM final (148 q, for orientation) |
|---|---|---|
| hit@1 / hit@5 (answerable) | 0.63 / 0.94 | – |
| MRR@10 | 0.77 | – |
| judge: correct / partial / wrong (answerable) | 9 / 6 / 0 of 16 | 59 / 30 / 9 of 123 |
| correct, share of answerable | 0.56 | 0.48 |
| strict accuracy (all key facts, gold cited) | 0.81 | 0.37 |
| hallucinated sentences | 0.12 | 0.18 |
| citation faithfulness | 0.90 | 0.79 |
| answerable refused | 1 / 16 | 24 / 123 |
| unanswerable refused | 5 / 5 (all by the LLM, layer 2) | 21 / 25 |
| mean answer time | 5.2 s | 5.0 s |

The two columns are not a fair comparison (21 easy concept questions vs. 148 questions with
tables, near misses and multi-hop); they only show that the pipeline carries over.

**Findings:**
- **Concept questions work.** Every answered question has the right core answer (no "wrong"
  verdict). All 6 "partial" verdicts come from one or two extra sentences the model adds beyond
  the context, e.g. linking seed/seedless plants to reproduction (m001) or "the effects of
  abscisic acid are not explained" (m002) — the textbook prompt's rule 1 is not always kept.
  One extra sentence is a real error (m010: chemosynthesis described as "an oxidation reaction");
  one "contradicted" verdict is a judge error (m003: the sentence is verbatim on p. 26).
- **Layer 1 does not fire on textbook text.** All 21 top-1 dense scores lie between 0.809 and
  0.902; the unanswerable ones (0.809–0.834) fall inside the answerable range (0.813–0.902).
  Textbook prose about neighbouring topics is close to any biology question. Layer 2 (the prompt)
  refused all 5 near misses. A sweep (`threshold_sweep.json`) shows 0.81 would catch 2 of 5 at no
  cost here, but 21 questions are too few to move the threshold on the same set that measures it;
  it stays 0.80.
- **Follow-up rewriting failed once (m015).** "Bunlardan hangisi çekirdeği bulundurur?" after
  "Bir nöron hangi temel kısımlardan oluşur?" was rewritten as a statement ("... soruluyor.");
  the rewrite guard rejects outputs that are not questions, so retrieval used the bare follow-up,
  found cell-nucleus pages and the model refused. Fixed afterwards (D-035, below).
- **Evaluation-set issues, not system errors:** m005 ("Homeostazi nedir?") was answered correctly
  from grade 11 p. 151, a page the set does not list as gold (grade 9 p. 38 only), hence the
  retrieval miss; m003's key fact "olgunlaşmayı" is a word form the model did not use
  ("olgunlaşmasını"). Left unchanged in this run; fixed afterwards (below).
- Cleaning mattered: before the soft-hyphen fix the grade-9 text had 952 split words
  ("hay- vanlarda") in exactly the chapters the concept questions come from.

### Fallback for rejected follow-up rewrites (D-035)

When the rewrite is rejected, retrieval now uses the previous question followed by the follow-up
(the user's own words) instead of the bare follow-up. Run:
`results/20261214-180029_meb_biology_answers` (judge qwen3.5:9b), same set and config.

| metric (MEB, 21 q) | before | after |
|---|---|---|
| judge: correct / partial / wrong (answerable) | 9 / 6 / 0 | 10 / 6 / 0 |
| strict accuracy | 0.81 | 0.88 |
| answerable refused | 1 / 16 | 0 / 16 |
| unanswerable refused | 5 / 5 | 5 / 5 |
| hallucinated sentences | 0.12 | 0.11 |

Only m015 changed: the query "Bir nöron hangi temel kısımlardan oluşur? Bunlardan hangisi
çekirdeği bulundurur?" retrieves grade 11 p. 49 at rank 1 and the answer names the cell body.
The other 20 verdicts are identical. ÖSYM set: the fallback only runs when a rewrite is rejected;
all 7 multi-turn rewrites of the final run were accepted, and regenerating them with the current
code gives the same 7 rewrites, so the 148-question results are unchanged by construction and
were not re-run.

### Evaluation-set fixes (m003, m005)

After the run above, two items of the set were corrected (notes in `meb_questions.yaml`):
m003's key fact became the stem "olgunlaş" (was "olgunlaşmayı"); m005 got grade 11 p. 151 as a
second gold page, and its key fact "kontrol mekanizması", which only the grade-9 page uses, was
replaced by "sabit", which both pages use. Runs: `results/20261214-181736_meb_biology_retrieval`,
`results/20261214-182005_meb_biology_answers`.

| metric (MEB, 21 q) | before the fixes | after |
|---|---|---|
| hit@1 / hit@5 | 0.63 / 0.94 | 0.69 / 1.00 |
| MRR@10 | 0.77 | 0.83 |
| strict accuracy | 0.88 | 1.00 |
| judge: correct / partial / wrong | 10 / 6 / 0 | 10 / 6 / 0 |

The answers and the judge verdicts are unchanged; only the rule-based measures moved. Strict
accuracy 1.00 is optimistic: both items were corrected after seeing the system's answers, and
the judge still marks 6 of 16 answers partial for extra unsupported sentences. The judge verdict
is the better summary of this set.


## Phase 15: Two more instruction-tuned generators (2026-12-14)

Question: does another instruction-tuned open model, of the same size or larger and with Turkish
among its languages, answer better than `qwen3.5:4b` on the same contexts? Decision: D-037 (no).

### Setup

- `configs/gemma3_4b.yaml` (`gemma3:4b`, Google, Gemma Terms of Use) and
  `configs/aya_expanse_8b.yaml` (`aya-expanse:8b`, Cohere, CC BY-NC 4.0, Turkish among its 23
  languages): copies of `final_struct_rerank.yaml` that differ only in `generation.model` (and
  `rewrite_followups: false`, since a replay uses the recorded rewrites). Same strict prompt,
  `temperature 0`, `seed 42`, `num_ctx 8192`, `think: false` (accepted by both models).
- `scripts/replay_answers.py` on `results/20261213-221132_final_struct_rerank_nogate_answers`
  (layer 1 at 0.80 on the recorded scores): all 148 contexts identical to the qwen reference run
  `results/20261213-210012_final_struct_rerank_answers`. Same machine (RTX 5050 8 GB), Ollama
  for all three; both new models run 100 % on the GPU (aya 6.3 GB loaded). Judge `qwen3.5:9b`.
- Smoke test (5 questions) before the full runs: answers in Turkish, citation markers in the
  expected format (`[1, 2]` is parsed), exact refusal sentence.

### Results

Runs: `results/20261214-193327_gemma3_4b_answers`, `results/20261214-195254_aya_expanse_8b_answers`;
comparison: `results/comparisons/20261214-201912_phase15_llms/comparison.md`.

| generator | correct / partial / wrong (judge, of 123) | correct share | strict acc. | key facts | answerable refused | unanswerable refused | gold cited | answers without citation | halluc. sentences | citation faithf. | utility | mean s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b | **59** / 30 / 9 | **0.48** | **0.37** | 0.45 | 0.20 | **21/25** | **0.88** | **0.00** | **0.18** | **0.79** | **+46** | 5.0 |
| gemma3:4b | 34 / 27 / 21 | 0.28 | 0.34 | 0.43 | 0.33 | 18/25 | 0.78 | 0.00 | 0.42 | 0.50 | +6 | **3.4** |
| aya-expanse:8b | 42 / 43 / 24 | 0.34 | 0.30 | **0.51** | **0.11** | 11/25 | 0.53 | 0.32 | 0.37 | 0.54 | +4 | 8.3 |

Utility as in D-031 (+1 correct, 0 refused or partial, -1 wrong or answered although
unanswerable). qwen: 1 answer not judged (q055, context limit).

- **Significance** (McNemar, exact, on judge "correct" over the 123 answerable questions): qwen
  alone 31 vs gemma alone 6 (p = 4e-5); qwen alone 28 vs aya alone 11 (p = 0.01). On strict
  accuracy (rules, judge-free) the differences are not significant: 16 vs 13 (p = 0.71) and
  23 vs 15 (p = 0.26).
- Correct by type (judge, qwen / gemma / aya): table 23 / 12 / 17 of 51, factual 24 / 15 / 19 of
  48, list 4 / 3 / 4 of 9, multi-turn 4 / 3 / 1 of 7, ambiguous 4 / 1 / 1 of 8.

### Observations

- **Two different failure modes.** gemma3:4b is too cautious where it should answer and not
  cautious enough where it should refuse: it refuses 41 answerable questions (10 of them answered
  correctly by qwen) but answers 7 unanswerable ones (q028, q029, q030, q062, q135, q138, q140).
  aya-expanse:8b answers almost everything: fewest false refusals (14) and the highest key-fact
  recall, but it refused only 5 of the 19 unanswerable questions that passed layer 1 (11/25 in
  total) and gave no citation marker in 32 % of its answers.
- **Judge-free measures point the same way** (strict accuracy, refusals, gold cited, citations
  missing), although strict accuracy alone does not separate the models significantly: the gap in
  the judge's "correct" comes mostly from extra sentences outside the context (aya adds closing
  remarks such as "this is stated in section 3.9", gemma lists unrelated rows), which the judge
  marks unsupported.
- **Judge check** (the judge is a Qwen model, D-016): answers that the rules count as correct,
  qwen's version judged correct but the other model's not: 8 for gemma, 10 for aya. Reading them,
  most verdicts are justified (gemma q015 lists four unrelated addresses; aya q024 invents
  "1 hour before" rules), a few are strict (aya q058: a correct one-line fee answer marked partial
  for a trailing "*Kaynak: [1], [3]*" line). Counting all of them as correct would still leave
  both models behind qwen (42 and 52 vs 59).
- **Latency:** gemma3:4b is the fastest generator tried (3.4 s), aya-expanse:8b the slowest
  Ollama model (8.3 s; 8B parameters).

## Phase 17: Subject guard for follow-up rewrites (2026-12-20)

During the browser test of Phase 16, "YKS başvuru ücreti ne kadar?" asked after an ALES question
was rewritten by qwen3.5:4b into the earlier ALES question; the answer came from the ALES guide.
The rewrite prompt already says that a question on a new topic must stay unchanged (rule 3 and
example 2); the 4B model does not always follow it.

### Setup

`data/eval/rewrite_cases.yaml`, 21 cases: the 7 recorded ÖSYM multi-turn questions
(`follow_up`), 12 topic switches that name a new exam or university (`switch`), 2 questions that
name the conversation's subject again (`same_subject`). `scripts/eval_rewrites.py` answers the
history question with the full pipeline (as in the UI), rewrites the last question once
(`final_struct_rerank`, temperature 0, seed 42) and scores the same rewrite twice: *before* =
usable-question check only (D-035), *after* = `choose_query` with the subject guard (D-039).
A query is correct if it contains the case's subject names. The top retrieved file of both
queries is recorded.

### Results

Run `results/20261220-162237_final_struct_rerank_rewrites`:

| kind | n | correct subject before | after | guard used |
|---|---|---|---|---|
| follow_up | 7 | 7 | 7 | 0 |
| switch | 12 | 9 | **12** | 4 |
| same_subject | 2 | 2 | 2 | 0 |

The four guarded cases:

| case | question (after) | rewrite (before) | top guide before → after |
|---|---|---|---|
| s01 | YKS başvuru ücreti ne kadar? | ALES eşit ağırlık puanında sözel testin ağırlığı nedir? | ALES → YKS |
| s04 | YKS'de sınava giriş belgesi nereden alınır? | ALES ve YKS sınavlarına giriş belgesi nasıl alınır? | ALES → YKS |
| s05 | YDS'de geç başvuru ücreti ne kadar? | YKS'de geç başvuru ücreti ne kadar? | YKS → YDS |
| s10 | YDS hangi dillerde yapılıyor? | ALES'te sayısal testin ağırlığı ne kadar? | ALES → YDS |

### Observations

- A quarter of the topic switches (3/12) lost their subject to the earlier conversation, and one
  more (s04) got the earlier exam added next to the new one; in all four, retrieval went to the
  wrong exam's guide. With the guard all four retrieve the right guide.
- The guard never fired on a real follow-up or a same-subject question, so the 148-question
  results are unchanged: none of their 7 follow-ups names a subject of its own.
- A first idea, "the rewrite must keep most words of the question", was dropped before any run:
  the recorded good rewrites paraphrase freely ("kaç kişi alıyor" → "kabul edilen öğrenci
  sayısı"), so names are the only part that must survive.
- Not caught: s08 "ODTÜ'de hazırlık sınıfı zorunlu mu?" after a dentistry question became
  "ODTÜ Diş Hekimliği programında …?" (a program name carried over; the same carry-over is right
  for a short follow-up like "Peki Hacettepe'de?"), and a name that is a single unsuffixed first
  word ("Hacettepe tıp kaç kişi alıyor?") is not recognised. 21 hand-written cases are a small
  set; the result shows the failure and the fix, not a rate.

### Elliptical follow-ups (D-040)

While writing the user guide, "Peki ALES'te?" after "YKS başvuru ücreti ne kadar?" was rewritten
to "2026 YKS sınavında ALES'e girecek adayların başvuru ücreti ne kadar?". The guard rejected it
correctly (it brings back YKS), but the fallback was the bare "Peki ALES'te?", which has no topic.
`swap_subject` now handles a question that is only one name plus filler words ("Peki", "Ya",
"durum ne"): it takes the last earlier question that is not itself elliptical and replaces its
one name that the new question does not keep ("ALES başvuru ücreti ne kadar?"). It runs only
where the guard has already rejected the rewrite, and never with a quote.

5 `elliptical` cases were added; a case may now list `absent` names (the earlier subject) that
the query must not contain. Run `results/20261220-182309_final_struct_rerank_rewrites`:

| kind | n | correct before | after | guard used |
|---|---|---|---|---|
| follow_up | 7 | 7 | 7 | 0 |
| switch | 12 | 7 | **12** | 5 |
| same_subject | 2 | 2 | 2 | 0 |
| elliptical | 5 | 3 | **5** | 2 |

The swapped cases: e01 → "ALES başvuru ücreti ne kadar?", e03 (after "YDS/2 ne zaman
yapılacak?", "Ya ALES?") → "ALES ne zaman yapılacak?". In e02, e04 and e05 the model's own
rewrite was correct and was kept. The *before* column of the switches changed from 9 to 7
between the two runs: the history answers are generated again in each run and the raw rewrite
depends on them; the guarded result is 12/12 in both.

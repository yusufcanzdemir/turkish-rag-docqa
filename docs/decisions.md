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

---

## D-014: Start a local Ollama server automatically

**Date:** 2026-10-17

**Status:** Superseded on 2026-10-18 — the auto-start was removed. Starting a detached server from
the web server process was unreliable on Windows (the UI waited for a server that did not come up,
and startup became slower). Ollama is now started by the user (desktop app or `ollama serve`); the
UI shows the LLM as unreachable until it answers.

**Decision:** With `generation.auto_start: true`, building the pipeline checks `GET /api/version` and,
if the server does not answer, starts `ollama serve` in the background (no console window, detached
from our process) and waits up to 30 s. Only local hosts are started; a remote host that does not
answer is an error. The executable is looked up on `PATH`, then in the default Windows install folder.

**Why:** The web UI, `ask.py` and the evaluation scripts all failed with a connection error when
Ollama had not been started by hand. The server is detached on purpose: like the Ollama desktop app
it keeps running after the UI stops, so the next run finds the model still loaded (~8 s saved).

---

## D-015: Evaluation design — page-level gold sources, rules first, judge on fixed sentences

**Date:** 2026-10-17

**Decision:**
- The evaluation set (`data/eval/questions.yaml`) is hand-checked YAML. Gold sources are
  (file, page) pairs, any of which counts as a hit; `key_facts` are short phrases copied from the
  page. `scripts/check_eval_set.py` verifies that every key fact occurs on a gold page.
- Retrieval: Hit@k, Recall@k and MRR at page level, without an LLM.
- Answers, rule-based: abstention rates, key-fact recall, citation of a gold page, latency.
  Multi-turn questions are answered after their history, so the follow-up rewrite is exercised.
- Answers, LLM judge: the answer is split into sentences **by code**; the judge labels each sentence
  (supported / unsupported / contradicted / no_claim) against the retrieved context and rates the
  whole answer against the reference (correct / partial / incorrect). Output is constrained by a
  JSON schema whose sentence array has exactly one item per sentence.
- A value correctly derived from the context (700 TL + 50% → 1.050 TL) counts as supported.

**Why:**
- Page-level gold sources keep the metrics comparable across chunking configs (D-007).
- Rule-based metrics are cheap and unbiased but only a bound: Turkish suffixes make a correct
  "Sistemlerdir" miss the key fact "Sistemleri", and an answer that contains the key fact can still
  contain wrong claims.
- Fixed sentences make judges and human reviewers label the same units, which is what makes their
  agreement measurable. A first version let the judge number the sentences: it confused sentence
  numbers with the citation markers inside them ("[5]"), causing 2 and 10 malformed outputs. A
  fixed array length (`minItems` = `maxItems`, enforced by Ollama) removed all of them.
- While building the set, two "misses" turned out to be missing gold pages (the same fact on
  another page). Failing questions are therefore read one by one before blaming the system.

---

## D-016: Judge `qwen3.5:9b`, chosen by blind human agreement; human labels for the baseline

**Date:** 2026-10-18

**Decision:** The LLM judge is `qwen3.5:9b` (`num_ctx` 4096, fully on the 8 GB GPU). The baseline
hallucination rate and accuracy reported in the thesis are the human-labelled ones. In later
comparisons the judge and the rule-based metrics are used as relative indicators, and the best
configurations are again checked by blind human review. The judge prompt is not tuned on the 96
labelled sentences; a tuned prompt would need new labels to be validated.

**Why:** Two judges were compared against 96 blindly labelled sentences and 23 rated answers
(`scripts/export_review.py` hides all verdicts; `scripts/score_review.py`):

| | qwen3.5:9b | aya-expanse:8b |
|---|---|---|
| Sentence label, Cohen's kappa | 0.26 | 0.12 |
| Hallucinated or not, kappa | 0.27 | 0.05 |
| Answer correctness, kappa | 0.36 | 0.27 |

`aya-expanse:8b` (different model family, Turkish explicitly supported) was included because a
judge from the generator's family may favour its answers. It was worse on every measure, labelled
clear errors as correct and used "no_claim" for factual sentences. Both judges mostly fail on
sentences whose words are in the context but whose claim is not supported by it (rules of one
programme presented as general YKS rules): 12–13 sentences the human labelled unsupported were
labelled supported. Agreement is fair at best (kappa ≈ 0.3; with 96 sentences roughly ±0.2), so
the judge alone is not trusted for absolute numbers.

---

## D-011 addendum: threshold re-checked on the evaluation set (2026-10-18)

With follow-up rewriting, the lowest top-1 score of an answerable question is 0.830 and the highest
of an unanswerable one 0.893 (`scripts/calibrate_threshold.py`). `min_score` stays at **0.80**:
0 answerable questions lost, 2 of 10 unanswerable caught by layer 1 (the LLM catches 7 more).
Raising it to 0.82 would catch one more question that the LLM already refuses, while leaving a
margin of only 0.01 to the lowest answerable score on 35 questions. Re-check with the larger set
in Phase 9.

---

## D-017: Own BM25 implementation with a Turkish tokenizer; Snowball stemming

**Date:** 2026-10-18

**Decision:** Sparse retrieval uses our own in-memory BM25 (`rag_assistant/retrieval/bm25.py`,
k1 = 1.5, b = 0.75, Lucene IDF `ln(1 + (N − df + 0.5) / (df + 0.5))`) over the chunk text. The
tokenizer lowercases with `turkish_lower`, drops the suffix after an apostrophe ("Kozan'daki" →
"kozan", "10.15'te" → "10.15"), keeps numbers with inner separators whole ("0,50", "1.200"),
removes a short list of function and question words, and stems with the Snowball Turkish stemmer.
Stemming and title indexing are config options (`retrieval.bm25`).

**Why:**
- The formula fits in ~50 lines, is verified against a hand-computed example and builds the index
  for 1640 chunks in well under a second; a library added nothing we needed. `rank-bm25` 0.2.2 is
  no longer maintained and its IDF variant differs; `bm25s` remains an option if speed matters.
- Stemming is essential for Turkish: Hit@5 0.56 without stemming, 0.68 with prefix-5, 0.84 with
  Snowball (25 answerable questions, Phase 7). Snowball over-stems some names ("kozan" → "koza")
  and is inconsistent on others ("başvuru" → "başvur", "başvurular" → "başvuru"), yet it was best.
- Indexing document and section titles helped list questions but hurt factual ones: an exam name
  in the question then matches every chunk of that guide. Not used.

---

## D-018: Hybrid retrieval with RRF as the default; abstention gate on the dense score

**Date:** 2026-10-18

**Decision:** The default configuration (`DEFAULT_CONFIG = configs/hybrid.yaml`, used by the web UI
and the scripts) fuses the top 20 dense and top 20 BM25 results with Reciprocal Rank Fusion
(`rrf = Σ 1 / (60 + rank)`). The layer-1 abstention threshold is compared with the best **dense**
cosine score of the query (`SearchResult.gate_score`, `abstention_score()`), not with the RRF score.

**Why:**
- Hybrid was best on every retrieval measure: Hit@1 0.72 (dense 0.60, BM25 0.52), Hit@5 0.88,
  Hit@10 0.96, MRR 0.78, at the latency of dense retrieval (~45 ms).
- The two retrievers fail on different questions (dense: exact names in large tables; BM25:
  paraphrased and multi-turn questions), which is where rank fusion helps.
- RRF uses ranks because cosine (~0.8–0.9) and BM25 (~0–30) scores are on different scales.
  `rrf_k` 10, 20 and 60 gave the same Hit@k (MRR 0.75–0.79); the standard 60 is kept rather than
  tuned on 25 questions. Weighted fusion was not tried for the same reason.
- RRF scores (~0.03) would make a cosine threshold refuse everything. Gating on the dense score
  keeps the Phase 6 calibration valid; the top-1 gate scores of the hybrid runs equal the dense ones.

**Known weakness:** a chunk found by only one list gets at most 1/61, less than a chunk ranked
fifth by both (2/65). The Kozan row, ranked first by BM25 and missing from the dense list, drops to
rank 9. Re-ranking (Phase 8) is expected to address this.

---

## D-019: Rerankers compared: bge-reranker-v2-m3 and Qwen3-Reranker-0.6B (gte dropped)

**Date:** 2026-10-18

**Decision:** Re-ranking is a wrapper around any retriever (`RerankingRetriever`): it takes the
first 20 candidates, scores each (query, chunk text) pair with a cross-encoder
(`CrossEncoderReranker`, sentence-transformers) and returns the best k. Two Apache-2.0 models were
compared, both pinned to a commit hash: `BAAI/bge-reranker-v2-m3` (568M, XLM-RoBERTa encoder) and
`Qwen/Qwen3-Reranker-0.6B` (LLM reranker: logit of "yes" minus logit of "no"). Scores go through a
sigmoid so both are on a 0..1 scale. `max_length` is 1024 tokens: the longest chunk is ~540 tokens
for bge and ~630 for Qwen, so no pair is truncated.

**Why:**
- `Alibaba-NLP/gte-multilingual-reranker-base`, the planned second model, does not run with
  transformers 5.19. Its remote code (written for transformers 4) fails twice: buffers registered
  with `persistent=False` (`position_ids`, RoPE caches) stay uninitialised because transformers 5
  builds models on the meta device and only fills tensors found in the checkpoint, and the code
  calls `get_extended_attention_mask`, which transformers 5 removed. Patching both was judged too
  fragile.
- Lesson on `trust_remote_code`: the gte repository loads its code from another repository
  (`Alibaba-NLP/new-impl`). Pinning `revision` pins only the model repository; the code is taken
  from `main` of the other one unless `code_revision` is also given.
- Qwen3-Reranker loads natively (no remote code) and adds a different reranker family to the
  comparison. Its model card claims 100+ languages but does not list Turkish explicitly.
- Truncation matters more for an LLM reranker: cutting the end of the prompt removes the position
  where the "yes"/"no" logits are read.

---

## D-020: Re-ranking off by default; abstention gate stays on the dense score

**Date:** 2026-10-18

**Decision:** `configs/hybrid.yaml` (no re-ranking) remains `DEFAULT_CONFIG`. The re-ranking code
and the `rerank_bge` / `rerank_qwen` configs stay for the Phase 9 experiment matrix. Layer 1 of the
abstention mechanism keeps comparing the best dense cosine score with `min_score` (D-018); a
re-ranked result list carries that score as `gate_score`.

**Why** (35-question set, `qwen3.5:4b`, judge `qwen3.5:9b`, details in docs/experiments.md):
- Answers got worse, not better: correct 13 → 12 (bge) / 11 (Qwen) of 25; unanswerable questions
  refused 9/10 → 7/10 / 6/10; hallucinated sentences 0.20 → 0.27 / 0.20. Fully wrong answers fell
  from 3 to 1, but answers moved from "correct" to "partial".
- Re-ranking cannot add what the first stage missed, and the LLM sees the top 5: Hit@5 was 0.84–0.88
  for all three configs. Qwen improved Hit@3 (0.80 → 0.88) and MRR (0.78 → 0.79), bge did not.
- Both rerankers pushed the Kozan row (a line in a large Markdown table) out of the top 10 in
  favour of prose that mentions "başvuru merkezi".
- Rerankers score topical relevance, so near-miss questions (another year, another exam) get
  chunks that look very relevant, and the LLM answers instead of refusing. Several of these answers
  are "soft refusals" ("the documents are about YKS, not KPSS; YKS applications are …"), allowed by
  rule 4 of the system prompt.
- Cost: +0.3 s (bge) and +1.0 s (Qwen) retrieval per question, +0.5 s generation (answers ~25
  tokens longer), +1.1 GB GPU memory (Qwen peaks at 3.7 GB during queries, mostly full-vocabulary
  logits).
- As an abstention signal the top reranker score separates answerable from unanswerable questions
  better than the dense cosine (ROC-AUC 0.82–0.83 vs 0.72), but the near-miss questions score
  ~1.0, so a reranker threshold would not catch the questions that layer 1 currently misses.

**Revisit when:** the large table-heavy guide is added (Phase 9), where the first stage returns more
near-duplicates, or with a stricter prompt for near-miss questions.

---

## D-021: HNSW search breadth `ef_search` = 500

**Date:** 2026-10-18

**Decision:** Chroma collections are created with `hnsw_ef_search: 500` (`vectorstore` section of
every config) instead of Chroma's default 100. The value is part of `index_signature`, so an index
built with another value is rejected until it is rebuilt.

**Why:**
- HNSW is approximate. With the default, the best chunk for q035 was missed in 2 of 3 identically
  built indexes (cosine 0.8061 instead of the exact 0.8102). The gate compares this score with
  0.80, so for a borderline question the abstention decision could depend on how the graph was
  built. With 500, all 35 evaluation queries matched exact search.
- 1640 vectors: the extra search cost is negligible next to embedding the query.
- Chroma fixes `ef_search` at creation and silently ignores a new value when an existing
  collection is opened (`collection.modify` changes it only for clients opened afterwards); hence
  the signature check.

**Side finding:** 74 of the 1640 chunks are exact duplicates (the same pages appear in several
application guides). They can fill several of the 5 context slots with one passage; deduplication
is a Phase 9 candidate.

---

## D-022: Content-addressed chunks and indexes; experiment matrix with retrieval screening

**Date:** 2026-10-18

**Decision:** Generated files are named after their inputs, not after the config file:
`data/processed/chunks/<strategy>-<hash>.jsonl` (hash of the processed page contents and the
`chunking` section) and the Chroma collection `idx-<hash>` (hash of `index_signature`: embedding
model, passage prefix, fp16, chunks file, `hnsw_ef_search`). Experiments are described as a matrix
(`configs/matrix/*.yaml`: a base config and axes whose values patch it) and run by
`scripts/run_matrix.py`, which builds missing chunks and indexes once, keeps the last embedder and
reranker loaded (`ModelCache`) and evaluates retrieval for every combination. Only the best
retrieval configurations go on to the full pipeline with an LLM and a judge (stage B).

**Why:**
- Per-name files meant rebuilding identical chunks and indexes for every config (Phase 7–8 had
  six copies of the same 1640 vectors). A matrix of tens of configs would multiply that.
- A name says nothing about the contents; a hash cannot be stale. A changed setting, re-ingested
  pages included, gives a new file instead of silently reusing an old one.
- A full answer evaluation with a judge takes ~5 minutes per config on 35 questions and ~20 on
  150; retrieval-only evaluation takes seconds. The LLM can only use what is in the top 5, so
  screening on retrieval first is safe for the retrieval-side axes (chunking, embedding, search,
  re-ranking). Phase 8 showed the limit: retrieval metrics do not predict abstention behaviour,
  so the finalists are always checked end to end.
- Only one embedder and one reranker are kept loaded so GPU memory stays bounded; combinations are
  ordered to reload as rarely as possible.

**D-021 addendum (2026-10-18, Phase 9.1):** re-running dense retrieval with `ef_search` = 500
changed the Phase 6–7 dense numbers: Hit@5 0.80 → 0.84, Hit@10 0.88 → 0.92, MRR 0.69 → 0.70.
The relevant chunk of q015 had been missed by the approximate search. For all 35 questions the
top-10 scores now equal exact search; the remaining list differences are the order of exact
duplicate chunks with equal scores, which is arbitrary. Hybrid and BM25 results are unchanged.

---

## D-023: Structure-aware and semantic chunking added; fixed-size chunking stays the default

**Date:** 2026-10-18

**Decision:** Two chunkers were added next to `fixed_size`, both with at most 1000 characters per
chunk, no chunk crossing a page, and the shared section labelling, low-text filter and ids of
`chunking/assemble.py`:
- `structure`: whole paragraphs, list items and Markdown tables (`chunking/units.py`), packed up
  to 1000 characters and cut at every section heading; sections under 200 characters join the
  next one; long tables are split by rows with the header rows repeated in every piece.
- `semantic`: sentences (Turkish-aware splitting: list numbers "1.10.", "2.000", "T.C.", "vb."
  are not sentence ends) embedded with E5; a cut where the distance between neighbours is above
  the document's 90th percentile, once the chunk has 200 characters.
- Option `prepend_section` (all chunkers): the covering section heading is put in front of a chunk
  that does not contain it.
- A short last piece of a page (a heading whose text starts on the next page, half a sentence)
  joins the previous piece.
- The chunking source code is part of the chunks file hash, so a code change never reuses chunks
  built by the old code.

`fixed_size` (1000/200) remains the default.

**Why:** on the 25 answerable questions (hybrid retrieval) all strategies reach Hit@10 0.96 and
Recall@10 0.92–0.93, but fixed-size has the best Hit@1 (0.72 vs 0.56–0.64) and MRR (0.78 vs
0.68–0.75). Half of the lost first ranks are confusions between exam guides whose sections are
nearly identical (q017, q019, q021: the YDS or YKS guide ranked first for a question about the
other exam); the exam name is in the document title, not in the chunk. The new chunks look better
on inspection (no cut sentences or table rows, table headers repeated), which is not what the
retrieval metric rewards here. The differences are 2–4 questions, within the noise of this set;
they will be re-checked on the larger set with the 770-page guide (Phase 9.4–9.5).

**D-023 addendum (2026-10-18): document title in front of the chunk.** Option `prepend_title`
puts the document title (e.g. "2026 Yabancı Dil Bilgisi Seviye Tespit Sınavı (YDS/2) Kılavuzu")
before the section heading and the text. Results (`results/matrix/20261018-153922_chunking_title`):
- It mainly helps dense retrieval: Hit@1 structure + heading 0.40 → 0.64, fixed 0.60 → 0.64;
  BM25 is unchanged (the exam name occurs in every chunk of a guide, as in Phase 7).
- Fixed-size + title + hybrid is the best retrieval configuration so far: Hit@1 0.76, Hit@5
  0.96, MRR 0.82 (fixed + hybrid: 0.72 / 0.88 / 0.78). Better on q002, q009, q010, q014, q023,
  worse on q013, q019, q026. q014 (Kozan address) rises from rank 9 to 2: the title "ÖSYM
  Başvuru Merkezleri" matches the question; the guide confusions q017, q019, q021 are resolved
  in the structure variant.
- It is not the default yet: it is a finalist for the end-to-end evaluation (stage B), and the
  layer-1 threshold has to be re-checked first: with titles one answerable question scores
  0.799, just below `min_score` 0.80 (AUC of the gate score 0.72 → 0.74).

---

## D-024: Embedding models compared; no clear winner on 25 questions, three finalists

**Date:** 2026-10-18

**Decision:** The embedder accepts a pinned `revision` (part of the index signature when set) and
checks the model-card prefix rules: `query: ` / `passage: ` for E5 v1/v2
(`multilingual-e5-small|base|large`), an `Instruct: ...` query prefix and no passage prefix for
instruction-tuned models (`multilingual-e5-large-instruct`, `ytu-ce-cosmos/turkish-e5-large`,
`Qwen3-Embedding`). Four models were compared (`configs/matrix/embedding.yaml`); the default stays
`intfloat/multilingual-e5-large`. Finalists for the end-to-end evaluation on the larger set, all
with fixed-size chunks, document titles and hybrid retrieval: E5-large, Turkish-E5-large and
Qwen3-Embedding-0.6B.

**Why:**
- Hybrid + titles, 25 answerable questions: Hit@1 / Hit@5 / Hit@10 / MRR — E5-large 0.76 / 0.96 /
  0.96 / 0.82; Turkish-E5-large 0.80 / 0.92 / 0.96 / 0.85; BGE-M3 0.76 / 0.92 / 0.96 / 0.83;
  Qwen3-Embedding 0.76 / 0.96 / 1.00 / 0.85.
- Against E5-large per question: Turkish-E5 better on 2, worse on 2; BGE-M3 3 / 4; Qwen3 5 / 2
  (it is the first configuration to find q025 in the top 10). These are one or two questions.
- The document title matters more than the model: it improved hybrid retrieval with every model.
- Costs: Qwen3 doubles query latency (96 vs 42 ms) and needs 5.2 GB GPU memory while indexing
  (E5 / BGE-M3 / Turkish-E5: 2.7 GB) and is 4× slower at indexing; the others are equal.
- Score scales differ: E5-large gives unrelated passages ~0.75 cosine, the other models 0.2–0.4.
  The layer-1 threshold 0.80 is E5-specific and must be recalibrated for any other embedder.
- `Alibaba-NLP/gte-multilingual-base` was not tested: it uses the same remote code as the gte
  reranker, which does not run with transformers 5 (D-019).

---

## D-025: Programme tables of the YKS placement guide as one record per row

**Date:** 2026-10-18

**Decision:** The 775-page "2026 YKS Yükseköğretim Programları ve Kontenjanları Kılavuzu" was added.
With `ingestion.tables.wide_tables: records`, tables wider than `max_cols` and programme tables
(first header cell "KODU" / "PROGRAM KODU") are rendered by `RecordRenderer` as one line per data
row: `institution > unit > programme | column: value | ...`, empty cells left out, records
separated by blank lines. Institution rows ("... ÜNİVERSİTESİ / ENSTİTÜSÜ / AKADEMİSİ") and unit
rows (faculty, vocational school) set the context, which carries over rows, tables and pages of a
document; a new institution resets the unit; rows without code and name continue the previous
record; rows above the column header (a paragraph the detector took for a row) are kept as text.

**Why:**
- The programme tables (Tablo 3: 13 columns, Tablo 4: 24, Tablo 5: 6) hold ~22,700 rows. As
  plain text every cell became a line ("103310176 / Bilgisayar Mühendisliği / 4 / SAY / 95 ...")
  with neither the column meaning nor the university; Markdown with 24 columns is unreadable and
  loses the university as soon as a chunk starts below its row.
- A record answers "what was the 2025 minimum score of programme X at university Y" on its own,
  for retrieval (dense and BM25 see university, unit and programme name together) and for the LLM.
- Checks: all 22,739 programme codes of the plain text appear as records; the pages of the other
  five documents are byte-identical to before (their tables are unchanged). The text grows from
  3.0 M to 8.3 M characters because every row repeats its context; chunks grow from 1,640 to
  14,466.

**Known limitations:**
- The fee tables of foundation universities (~pp. 700–775) have no grid lines; they stay
  fragmented plain text ("Önlisans / İlk ve Acil Yardım / 320.000,00"), and which fee belongs to
  which programme is unclear.
- The condition numbers of a programme ("144") point to explanations ~400 pages later
  ("Bk. 144 ..."); questions about them need two retrievals (multi-hop).
- Ingestion takes ~9 minutes (table detection on every page).

**Effect on the existing 35 questions** (same configs before / after,
`results/matrix/20261018-155643_embedding` vs `results/matrix/20261018-165724_embedding`):
- E5-large + titles + hybrid keeps all metrics (Hit@1 0.76, Hit@5 0.96, MRR 0.82); dense E5-large
  is unchanged. Without titles hybrid drops (Hit@1 0.72 → 0.56, MRR 0.78 → 0.68).
- The drop is not caused by chunks of the new guide entering the results (it is first for only
  3–4 of 35 questions) but by BM25 statistics: IDF and average chunk length are corpus-wide.
  BM25 alone: Hit@5 0.84 → 0.76; in all 9 changed questions the top 5 contains no chunk of the new
  guide. q014 (Kozan) falls out of the BM25 top 10: "kozan" occurs in many records of Çukurova
  University's Kozan vocational school and lost its IDF.
- BGE-M3 and Qwen3-Embedding lose more than the E5 models with the larger corpus (Qwen3 + titles +
  hybrid: Hit@5 0.96 → 0.88, MRR 0.85 → 0.80).

---

## D-026: Evaluation set extended with LLM-drafted, human-checked questions from a random page sample

**Date:** 2026-10-18

**Decision:** The set grows from 35 to ~150 questions. ~90 are drafted by an LLM that is not part
of the system under test (Claude) from a seeded, stratified random sample of pages
(`scripts/sample_pages.py`, seed 42: programme tables, programme rows with conditions, fee tables
and prose of the placement guide; prose and tables of the other guides; existing gold pages
excluded), and checked one by one by a person; ~25 are written freely by the person. Questions
carry `origin` (human / drafted) and `tags`; run records store the hash of the question file.

**Why:**
- With 25 answerable questions one question is 0.04 of a metric; most Phase 8–9 differences were
  within that. With ~150 it is below 0.01.
- Writing 100+ questions with verified key facts and pages by hand would take days; checking a
  draft against its page takes a minute or two.
- Two biases are controlled: selection (the drafter would favour pages where a question is easy
  to write; pages and, for table pages, the row are drawn at random) and circularity (questions
  phrased by the generator or judge model, Qwen, would favour that model; the drafter is another
  model). Questions written freely by the person add phrasings an LLM would not produce (typos,
  incomplete or combined questions).
- Drafted and human questions can be reported separately to check whether drafted questions are
  easier.

---

## D-027: Final configuration: hybrid over titled chunks, deduplicated results, strict prompt

**Date:** 2026-10-18

**Status:** Superseded on 2026-12-08 by D-029 (re-checked on the 148-question set).

**Decision:** `DEFAULT_CONFIG = configs/final_strict.yaml`, used by the web UI and the scripts:
fixed-size chunks (1000/200) that start with the document title, E5-large in fp16, hybrid
retrieval (dense + Snowball BM25, RRF k=60), identical chunks dropped from the results
(`retrieval.dedup`, `DedupRetriever`), no re-ranking, `qwen3.5:4b`, the strict system prompt
(`generation.system_prompt: strict`: a question about a specific exam, year, university or
programme that the context does not cover gets the refusal sentence, not another exam's
information), layer-1 threshold 0.80 on the dense cosine.

**Why** (35 questions, corpus with the placement guide, judge `qwen3.5:9b`):

| config | correct / partial / wrong | halluc. | citation faithfulness | unanswerable refused | s |
|---|---|---|---|---|---|
| hybrid (previous default) | 11 / 11 / 2 | 0.24 | 0.65 | 6/10 | 3.2 |
| final (titles + dedup) | 12 / 9 / 3 | 0.22 | 0.77 | 7/10 | 3.6 |
| final + strict prompt | **14** / 8 / 2 | **0.21** | **0.80** | 7/10 | 3.5 |

- Titles were the best retrieval change of Phase 9 and the only one robust to the 9× larger
  corpus (Hit@1 0.76, Hit@5 0.96, MRR 0.82 with and without the guide; D-023, D-025).
- Deduplication: titles already make copies of the same page in different guides distinct
  (285 → 106 identical chunks); the remaining ones are the explanatory paragraph repeated at the top
  of every page of a multi-page table. Dropping repeats keeps the first result, so the abstention
  score is unchanged; Hit@3 0.84 → 0.88.
- The strict prompt improved correctness and citation faithfulness but not refusals: the same
  three unanswerable questions are still answered (q029 e-YDS fee, q031 2026 minimum score,
  q034 ATM problem). q031 is now a borderline case: the guide gives 2025 scores, and the answer
  cites them while saying that 2026 scores are not given — a correct "soft refusal" that the
  rule-based check counts as answered.
- Threshold re-check (`calibrate_threshold.py` on the final run): 0.80 still loses no answerable
  question (minimum 0.843 after follow-up rewriting) and refuses 3 of 10 unanswerable ones without
  an LLM call; 0.85 would lose one answerable question.
- With 25 answerable questions and a judge with kappa ≈ 0.3 these are indications, not proof; the
  extended question set (Phase 9.5, pending review) is needed to confirm them.

**Seen in the final UI check** (`POST /api/ask`): correct cited answers for programme rows and a
correct refusal for a programme that does not exist (Boğaziçi Tıp), but also two known weaknesses:
the LLM read the wrong one of two similar rows ("Bilgisayar Mühendisliği" vs "Bilgisayar
Mühendisliği (M.T.O.K.)" at Selçuk University), and a condition question was answered wrongly
because the condition text ("Bk. 320") is on another page and was not retrieved (multi-hop).

---

## D-028: Statistics view in the web UI, read live from results/

**Date:** 2026-10-18

**Decision:** The web UI gets a second view behind a left rail button: all experiment results as
charts and tables (summary tiles, project progression, retrieval and answer runs, experiment
matrices, abstention threshold sweep and signal AUCs, per-question comparison of up to four runs,
question-set composition). The server reads `results/`, the question set and the drafts on each
request (`GET /api/stats`, `GET /api/stats/run`); the result is reused only while no input file
changes. Charts are hand-written SVG without a library.

**Why:**
- Results change whenever an experiment runs; a page generated once (like the Markdown reports)
  goes stale, and the comparison of configs per question is the most useful view for analysis.
- Reading the files keeps one source of truth: every number in the view can be traced to a run
  folder with its config and environment.
- No chart library: the UI is already plain HTML/JS, works offline, and the few chart forms needed
  (grouped and stacked bars, numbered scatter, lines, heat cells) are small. Colours follow the
  dataviz method: a categorical palette validated on the dark surface (#0a0a0a; adjacent CVD
  ΔE ≥ 8.4, contrast ≥ 3:1), status colours with text labels, a single-hue ramp for ranks.
- Run ids are paths below `results/`; anything resolving outside it, or not a run folder, is
  refused.
- Static files are served with `Cache-Control: no-cache` and the page references them with a
  version (`/static/style.css?v=<mtime>`): without it, a browser showed the new page with a stale
  cached stylesheet (heuristic freshness), which broke the layout of the first version.
- Charts are drawn at the container's pixel width and redrawn on resize (scaled SVG text was
  blurry); the per-question comparison uses explicit run pickers instead of table checkboxes.

---

## D-029: Final configuration re-chosen on the 148-question set: structure-aware chunks + re-ranking

**Date:** 2026-12-08

**Decision:** `DEFAULT_CONFIG = configs/final_struct_rerank.yaml`: structure-aware chunks with
section heading and document title (`chunking.strategy: structure`, `prepend_section`,
`prepend_title`), E5-large, hybrid retrieval (dense + Snowball BM25, RRF k=60), deduplicated results,
`BAAI/bge-reranker-v2-m3` over the hybrid top 20, `qwen3.5:4b` with the strict prompt, layer-1
threshold 0.80 on the dense cosine. Supersedes D-027 and the "re-ranking off" part of D-020.

**Why** (148 questions: 123 answerable, 25 unanswerable; judge `qwen3.5:9b`; details in
docs/experiments.md, "Phase 9.5–9.6"):

| config | gold page in context | strict acc. | correct (judge) | halluc. | citation faithf. | false refusals | unanswerable refused | s |
|---|---|---|---|---|---|---|---|---|
| dense (baseline) | 0.67 | 0.28 | 0.35 | 0.23 | 0.76 | 0.27 | 22/25 | 3.4 |
| final_strict (D-027) | 0.77 | 0.36 | 0.40 | 0.24 | 0.75 | 0.21 | 21/25 | 3.2 |
| final_strict + bge | 0.83 | **0.42** | 0.40 | 0.23 | 0.74 | **0.20** | 20/25 | 3.5 |
| **structure + title + bge** | **0.85** | 0.38 | **0.54** | **0.16** | **0.81** | 0.21 | 21/25 | 3.6 |

- Retrieval screening (`configs/matrix/final_check.yaml`): structure + title + bge reaches Hit@1
  0.67, Hit@5 0.83, MRR 0.74 (titled fixed chunks without re-ranking: 0.50 / 0.76 / 0.59).
- On 25 answerable questions re-ranking and structure-aware chunking looked useless (D-020, D-023);
  on the larger, table-heavy set both are clear gains. Structure-aware chunks repeat the table
  header and section heading in every piece, which helps on the placement guide.
- Rules and judge disagree on the winner (strict accuracy 0.42 vs 0.38; judge 0.40 vs 0.54). Reading
  the 29 questions the judge moved showed real improvements (e.g. the explicit years of a joint
  programme) as well as judge noise (kappa ≈ 0.3, D-016). The decision rests on all measures
  together: context hit rate, judge accuracy, hallucination rate and citation faithfulness.
- Cost: +0.3 s per question for re-ranking; GPU memory for the reranker (~1.1 GB) fits next to
  the LLM on the 8 GB GPU.

**Open:** the 0.80 threshold, calibrated on 35 questions, refuses 5 answerable colloquial
questions without Turkish characters; 0.79 would lose 1 and still catch 4 of 25 unanswerable
questions without an LLM call. Not changed: it was measured on the test set and needs a separate
validation set.

---

## D-030: Bilge-embedding-1B evaluated; E5-large stays the default embedding

**Date:** 2026-12-13

**Decision:** `BILGEM-AI/Bilge-embedding-1B` (TÜBİTAK BİLGEM, released 2026-12-11, Bilge Community
License) is kept as an experimental config, `configs/bilge_embed.yaml`, identical to
`final_struct_rerank.yaml` except for the embedding. The default stays E5-large (D-029). The
embedder gained `trust_remote_code` (only with a pinned `revision`), `bf16`, a guard for Bilge's
Turkish query instruction and a shim for Normalize configs saved by sentence-transformers < 6.
Layer 1 of the abstention is off in the Bilge config (`min_score: 0.0`).

**Why** (148 questions, judge `qwen3.5:9b`, both runs on the same machine on the same day;
details in docs/experiments.md, "Phase 11"):

| embedding | Hit@1 | Hit@5 | MRR@10 | strict acc. | correct (judge) | halluc. | false refusals | unanswerable refused | layer-1 AUC | s |
|---|---|---|---|---|---|---|---|---|---|---|
| E5-large | **0.67** | 0.83 | **0.74** | 0.37 | 0.48 | 0.18 | 24 | 21/25 (6 by layer 1) | **0.70** | **5.0** |
| Bilge-embedding-1B | 0.65 | 0.83 | 0.73 | **0.41** | **0.53** | **0.17** | **18** | 21/25 (0 by layer 1) | 0.60 | 11.5 |

- **Quality: no significant difference.** Bilge is slightly ahead on the answer metrics, but
  McNemar on the per-question outcomes gives p = 0.27 (strict) and p = 0.33 (judge "correct"). The
  same E5 config run on the original Windows machine (2026-12-08) and here differs by as many
  judge verdicts (26) as E5 and Bilge do: only 50 of 148 answers are identical although retrieval
  is (143/148 identical lists), because Ollama output changes with the machine and version even
  at temperature 0 with a fixed seed. Differences of this size are within environment noise.
- **Abstention: clearly worse.** The Bilge cosine ranges 0.2–0.7 and separates answerable from
  unanswerable questions worse than E5 (AUC 0.60 vs 0.70). The loss-free threshold (0.24) would
  catch 1 of 25 unanswerable questions with a margin of 0.004, and 1 of 6 clearly off-topic test
  questions (weather, recipe, football; Bilge 0.20–0.40, E5 0.74–0.79, all below 0.80). A wide
  score range does not mean better separation. Layer 2 (the prompt) still refused 21/25.
- **Cost: clearly higher on the 8 GB GPU.** Embedder and reranker peak at 3.7 GB with Bilge (2.4 GB with E5); with
  the reranker and `qwen3.5:4b` the LLM no longer fits and Ollama puts 33 % of it on the CPU:
  11.5 s per question instead of 5.0 s. Vectors have 2048 dimensions (index ~2× larger), indexing
  takes 12 min, and the model runs code from its repository (reviewed, pinned to commit
  `fe3d333f`).
- **Retrieval: even.** Hybrid + bge reranking hide most of the difference that dense retrieval
  showed in a smoke test (small documents, dense only: Hit@5 0.71 vs 0.75, MRR 0.53 vs 0.63).
  Per question, E5 wins mostly on colloquial questions without Turkish characters (5 of 6), Bilge
  mostly on formal table and list questions (4 of 5): an observation on 11 questions, not a
  result.
- Bilge-9B-base, the generative model of the same release, is a base model without instruction
  tuning or chat template (model card: not for direct question answering) and needs 18 GB in bf16;
  it is not usable as the generator without fine-tuning.

**Notes:** `fp16` gives cosine ≥ 0.9964 to the bf16 vectors, so the config uses `bf16`; prefix
strings give vectors identical to the model's own prompts. The model card's TR-TEB numbers
(retrieval 60.86 vs E5 58.57) are averages over 47 datasets and did not carry over to this
collection. The reranker score is a better abstention signal than either dense cosine
(AUC 0.77 for both configs) but has no loss-free threshold; see future work.

---

## D-031: Layer 1 stays on the dense cosine at 0.80; a reranker gate does not pay off

**Date:** 2026-12-14

**Decision:** No change to the abstention mechanism. Layer 1 keeps the dense cosine threshold
0.80 (D-011, D-029); no reranker-score or combined gate is added. Gates are compared offline with
`scripts/analyze_gate.py` (`rag_assistant.evaluation.gate`), which answers records now support
through the ranking scores they store.

**Method:** one answers run of the final config with layer 1 off
(`configs/final_struct_rerank_nogate.yaml`), judged by `qwen3.5:9b`. Each question gets the
utility of letting the LLM answer: +1 correct, 0 refused (or partially correct), -1 wrong or
answered although unanswerable. A gate turns the questions it refuses into 0, so its utility
follows exactly from this run: the 137 questions that passed the 0.80 gate got identical answers
with and without layer 1, and identical answers got identical judge verdicts (103/103).
Thresholds are fitted on training folds and scored on held-out folds (stratified 5-fold CV,
50 repeats), to avoid tuning on the test set (the open point of D-029).

**Why** (148 questions; without layer 1: 60 × +1, 74 × 0, 14 × -1 = +46):

| gate | held-out utility | gain vs none [5–95 %] | repeats with a gain |
|---|---|---|---|
| none | +46.0 | – | – |
| dense cosine ≥ 0.80 (current) | +46.0 | ±0 | – |
| dense cosine, fitted | +43.2 | -2.8 [-4, -1] | 0 % |
| reranker score, fitted | +45.8 | -0.2 [-3, +2] | 32 % |
| dense OR reranker, fitted | +44.6 | -1.4 [-4, +2] | 16 % |
| logistic regression on both | +44.3 | -1.7 [-5, 0] | 0 % |

- Fitted on all 148 questions, a reranker threshold (0.15) reaches +49: a gain that disappears
  on held-out questions. Choosing it on the test set would have reported an improvement that
  does not exist.
- The reranker separates answerable from unanswerable questions well (AUC 0.80, dense 0.70) but
  not harmful from harmless answers (AUC 0.53, dense 0.49). Retrieval failures, which a score can
  see, are already refused by layer 2: the LLM says it does not know when the context lacks the
  answer, also for all 6 unanswerable questions the 0.80 gate refuses. The remaining harmful
  answers are reading and reasoning errors on a correctly retrieved context (7 of 14 have a
  reranker score > 0.9) and near misses (q031, a 2026 score answered with 2025, scores 0.99).
- The current gate is accuracy-neutral on this set (it refuses one correct answer, q108, and one
  wrong one, q045) but skips the LLM for 11 questions (~4.7 s each) and refuses clearly off-topic
  questions instantly, so it stays.
- Sensitivity: if partially correct answers count as -1, a reranker threshold of ~0.80 gains
  +7.4 [+4, +10] in every repeat, by refusing 41 % of all questions. Whether that trade is wanted
  depends on how harmful a partial answer is; with the agreed scoring it is not.

**Consequence:** improving abstention further needs a signal about the answer, not the
retrieval: e.g. checking that the exam, year and entity of the question appear in the context
(near misses), or a verification step on the generated answer.

---

## D-032: Bilge-9B-base does not replace qwen3.5:4b as the generator

**Date:** 2026-12-14

**Decision:** `qwen3.5:4b` stays the generator. Bilge-9B-base (TÜBİTAK BİLGEM's Turkish base
model) can be run on the 8 GB GPU and prompted few-shot (`configs/bilge9b_fewshot*.yaml`,
backend `transformers_fewshot`), but it answers far fewer questions correctly. The few-shot
backend and the replay tool stay in the repository for later generator comparisons.

**Method:**
- Ollama's llama.cpp cannot load the model's GGUF files (unknown `bilge` pre-tokenizer; the
  "stock" GGUF with the `llama-bpe` pre-tokenizer splits 7.3 % of apostrophe lines differently).
  The official weights (pinned commit) are loaded with transformers in 4 bit (NF4,
  bitsandbytes); the input embedding table (1.1 GiB) is kept in RAM, an exact lookup, so that
  prompts of up to ~4.5k tokens fit (GPU peak 6.4 GiB).
- A base model has no chat template and ignores instructions, so the rules are shown, not told:
  a short header, worked examples (context, question, cited answer, and one exact refusal) and
  the real context, question and `Cevap:` (`generation/fewshot.py`). Example chunks are neither
  gold pages nor retrieved for any evaluation question. Greedy decoding; generation stops at a
  blank line, a new `Soru:`/`Bağlam:`, or (v2) a repeated 80-character span.
- Replay (`scripts/replay_answers.py`): Bilge gets exactly the chunks, scores and rewritten
  questions of the no-gate run of the final config (D-031), with layer 1 at 0.80 applied to the
  recorded scores, so that only the generator differs. The qwen reference run saw the same
  contexts (137/137 identical) and the same layer-1 decisions (148/148).
- Two prompt versions, both reported. v1 (2 cited examples, refusal last) was fixed before the
  run; v2 (4 cited examples incl. 2 tables, refusal in the middle, repetition stop) was designed
  after v1 from its aggregate failure modes (69 refusals of answerable questions, 7 loops), not
  from individual questions.

**Why** (148 questions, judge `qwen3.5:9b`):

| generator | correct (judge, of 123) | partial | wrong | answerable refused | unanswerable refused | halluc. sentences | strict acc. | utility | mean s |
|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b (final) | **59 (0.48)** | 30 | 9 | 24 | 21/25 | **0.18** | **0.37** | **+67** | 5.0 |
| Bilge-9B-base v1 | 19 (0.15) | 7 | 21 | 74 | 24/25 | 0.55 | 0.05 | +21 | 5.0 |
| Bilge-9B-base v2 | 19 (0.15) | 21 | 41 | 42 | 19/25 | 0.43 | 0.08 | -9 | 6.0 |

(utility as in D-031: +1 correct, 0 refused or partial, -1 wrong or answered although
unanswerable.)

- The gap is significant: qwen alone correct on 48 questions, Bilge alone on 8 (McNemar
  p ≈ 5e-8, both versions).
- Tables are the weakest point: 3 of 51 table questions correct (qwen 23).
- v2 traded refusals for wrong answers: 32 fewer refusals of answerable questions but no more
  correct answers, 20 more wrong ones and 5 more answered unanswerable questions. Its citations
  are rarely faithful (judge: 0.22 of cited sentences supported, qwen 0.79).
- Bilge-9B-base is larger than qwen3.5:4b but was not instruction-tuned; few-shot prompting does
  not make up for that on grounded, cited answers. Note: the judge is a Qwen model and may
  prefer Qwen-style answers (D-016), but a gap of this size is not explained by that.

**Consequence:** Bilge's generative model is not usable in this system without instruction
tuning (e.g. a Turkish RAG fine-tune). The comparison method (replaying recorded contexts) is the
cheapest fair way to test any future generator.

## D-033: A second document set (MEB biology textbooks) as a separate config

**Decision:** Three MEB biology textbooks (grades 9–11, tymm.meb.gov.tr) are added as a second
document set with their own config, `configs/meb_biology.yaml`, instead of being added to the
ÖSYM collection.

- The config is a copy of the default (`final_struct_rerank.yaml`). Only these differ: the data
  paths (`data/raw/meb`, `data/processed/meb`, `data/sources_meb.yaml`), `ingestion.dehyphenate`,
  `generation.system_prompt: textbook` and a `ui:` section (title, intro, example questions).
- A separate `processed_dir` gives the config its own chunks file and Chroma collection (both are
  content-addressed), so the ÖSYM index, the 148-question evaluation and all earlier results are
  unchanged.
- Cleaning: soft hyphens (U+00AD) are always removed; a soft hyphen at a line end joins the word
  (952 cases in the grade-9 book, none in the ÖSYM guides). Joining "lowercase-<newline>lowercase"
  is opt-in (`dehyphenate`): the textbooks hyphenate by syllable ("ola-/rak", ~1,950 cases, all
  but one sampled case syllable breaks), but the ÖSYM guides break lines at real compounds
  ("e-/devlet", "kimya-/biyoloji"), so it stays off there.
- `textbook` prompt: rules 1, 2, 6, 7 (context only, citations, exact refusal sentence, length)
  are those of the ÖSYM prompt; the exam-specific rules become "keep to the textbook's terms" and
  "no information about a similar concept instead of the one asked".
- Saved conversations in the UI are stored per config (`conversations.v1:<config>`), so two
  servers on the same address do not mix their chats.

**Why:** Mixing the textbooks into the ÖSYM index would change retrieval for every evaluated
question and make the results of Phases 6–13 incomparable. A separate config also shows that the
config-driven design carries over to another document type without code changes beyond
cleaning.

**Status / limits:** Evaluated on a 21-question mini set (docs/experiments.md, Phase 14):
9 of 16 answerable questions correct and 6 partial (10 after D-035; m003/m005 of the set corrected afterwards) (extra unsupported sentences), none wrong,
5 of 5 unanswerable refused. Layer 1 (0.80, calibrated on ÖSYM) never fires on the textbooks:
all top-1 scores are 0.81–0.90 and the unanswerable ones overlap the answerable ones, so the
refusals come from the prompt (layer 2). Too few questions to recalibrate. Some headings
in the grade-11 book have a dotless "I" in the PDF text layer ("BITKISEL HORMONLARIN"), so the
section titles in citations show it too.

## D-034: Users can upload their own PDF in the web UI

**Decision:** The web UI accepts a PDF upload. Each upload gets its own folder
(`data/uploads/<id>/`, id = first 12 hex digits of the file's SHA-256), a config generated from
the running main config and its own Chroma collection. Questions are sent with the selected
document id; the main collection stays the default.

- Same pipeline, no new code path: the generated config only changes the data paths, turns
  `dehyphenate` off (unknown document, real compounds possible), sets
  `generation.system_prompt: document` and empties the example questions. Ingestion was moved
  from `scripts/ingest.py` into `rag_assistant.ingestion.run` so the script and the server share
  it (pages output byte-identical before and after).
- Processing runs in a background thread, one upload at a time, after the main pipeline has
  loaded; it reuses the loaded embedder and reranker (`ModelCache`), so an upload does not load
  a second copy of E5-large. Embedding takes the same lock as answering.
- The same file uploaded twice is recognised by its hash and not processed again. A failed
  upload is kept with its error message and processed again when uploaded again; uploads that
  were interrupted by a restart are marked failed at start-up.
- Checks before any work: PDF signature, not encrypted, at most 50 MB and 300 pages. After text
  extraction, fewer than 200 characters per page on average means a scanned PDF; it is rejected
  with a message, because there is no OCR.
- `document` prompt: the rules of the ÖSYM prompt (context only, citations, exact refusal
  sentence) without exam-specific wording. Layer 1 keeps the 0.80 threshold.

**Why:** A user-facing demo should work on any document without the command line, and the
config-driven design makes that a matter of writing a config, not new retrieval code. Separate
folders and collections keep the evaluated ÖSYM index unchanged.

**Status / limits:** Tested end to end in a browser with a 38-page ÖSYM guide (38 pages, 187
chunks, ready in 6 s on GPU; cited pages open in the PDF panel). Not evaluated with a question
set: the 0.80 threshold and the prompt were calibrated on ÖSYM and may refuse more or less often
on other documents. Uploads are stored only on the server's machine and are not authenticated;
the server is meant to run locally.

## D-035: A rejected follow-up rewrite falls back to "previous question + follow-up"

**Decision:** If the rewritten follow-up is rejected by the guard (not a single question ending in
"?", or too long), retrieval uses the most recent earlier question followed by the follow-up
(and the quote, if any), e.g. "Bir nöron hangi temel kısımlardan oluşur? Bunlardan hangisi
çekirdeği bulundurur?". Before, it used the follow-up alone.

**Why:** A bare follow-up ("Bunlardan hangisi …?", "Peki kaç kişi alıyor?") has no topic, so
retrieval finds unrelated pages and the model refuses (m015). The guard itself stays: a rejected
rewrite may be an answer and may be invented (Phase 5). The fallback contains only the user's
own words, so it cannot add invented content; the cost is a longer query whose earlier topic may
dominate when the user changes topic, which only matters in the rare rejected case.

**Status:** MEB mini set: m015 fixed, the other 20 verdicts unchanged (docs/experiments.md,
Phase 14). ÖSYM: no rewrite of the 7 multi-turn questions is rejected, so the 148-question
results are unchanged and were not re-run.

## D-036: A source-support badge from the top reranker score, not a "confidence" score

**Decision:** Every answer that is not a refusal gets a level from the reranker score of the best
retrieved chunk: high (≥ 0.80), medium (0.15–0.80), low (< 0.15). The thresholds are in
`reranking.support` of `final_struct_rerank.yaml` and `meb_biology.yaml` (uploads inherit them);
without a reranker there is no badge, because RRF and cosine scores have other scales. The UI
calls it "Kaynak desteği" and its tooltip says that high support does not guarantee a correct
answer.

**Evidence** (run `20261213-221132_final_struct_rerank_nogate_answers`, layer 1 off, 105
answered questions, judge qwen3.5:9b; answering an unanswerable question counts as wrong):

| band | answers | correct | partial | wrong |
|---|---|---|---|---|
| high (≥ 0.80) | 80 | 0.66 | 0.26 | 0.07 |
| medium (0.15–0.80) | 19 | 0.37 | 0.26 | 0.32 (1 answer not judged) |
| low (< 0.15) | 6 | 0.00 | 0.67 | 0.33 |

The top reranker score separates correct from other answers with AUC 0.66; the dense cosine
used by layer 1 only reaches 0.55. On the MEB set the 16 answered questions score 0.56–1.00
(15 of 16 high) and the 5 unanswerable ones 0.002–0.17.

**Why these thresholds and this wording:** 0.15 and 0.80 are the thresholds Phase 12 fitted as
refusal gates (partial = 0 and partial = −1); they are reused, not fitted again on the bands
above, but they come from the same 148 questions, so the table is in-sample. The signal is weak,
so it is shown as how well the sources match, not as a probability that the answer is right,
and the answer is still shown at every level (Phase 12: refusing on it does not pay off when
partial answers count as useful).

**Status:** Checked in the browser: "ALES eşit ağırlık … sözel testin ağırlığı" → high;
"e-YDS sınavının ücreti" → medium (the answer gives the YDS/2 fee, a wrong exam); "normal kol
saati de mi yasak" → low (the sources do not answer it).


## D-037: qwen3.5:4b stays the generator after comparing gemma3:4b and aya-expanse:8b

**Date:** 2026-12-14

**Decision:** `qwen3.5:4b` stays the generator of the default configuration. Two other
instruction-tuned open-weight models that fit the 8 GB GPU, `gemma3:4b` (same size, another
family) and `aya-expanse:8b` (larger, multilingual with Turkish), answer fewer questions correctly
and refuse unanswerable questions less reliably. Their configs (`configs/gemma3_4b.yaml`,
`configs/aya_expanse_8b.yaml`) stay for later comparisons.

**Method:** the replay of D-032: both models get exactly the 148 recorded contexts, scores and
rewritten questions of the no-gate run of the final config, with layer 1 at 0.80 on the recorded
scores, so only the generator differs. Same machine and Ollama as the qwen reference run, same
strict prompt and decoding settings, judge `qwen3.5:9b`. Non-Qwen models were chosen on purpose,
so that a Qwen judge cannot explain a result in qwen's favour away; licenses read from the Ollama
registry (Gemma Terms of Use; CC BY-NC 4.0). Both are open weights, not OSI open source.

**Why** (148 questions, details in experiments.md, Phase 15):

| generator | correct (judge, of 123) | strict acc. | answerable refused | unanswerable refused | halluc. sentences | utility | mean s |
|---|---|---|---|---|---|---|---|
| qwen3.5:4b | **59 (0.48)** | **0.37** | 0.20 | **21/25** | **0.18** | **+46** | 5.0 |
| gemma3:4b | 34 (0.28) | 0.34 | 0.33 | 18/25 | 0.42 | +6 | **3.4** |
| aya-expanse:8b | 42 (0.34) | 0.30 | **0.11** | 11/25 | 0.37 | +4 | 8.3 |

- Judge "correct": qwen better than gemma (31 vs 6 questions, McNemar p = 4e-5) and than aya
  (28 vs 11, p = 0.01). Rule-based strict accuracy alone does not separate them (p = 0.71, 0.26).
- The judge-free measures agree on the direction: gemma refuses a third of the answerable
  questions yet answers 7 unanswerable ones; aya refuses only 11 of 25 unanswerable questions and
  cites no source in 32 % of its answers. For an assistant whose point is "cite or say I don't
  know", these matter more than the strict-accuracy tie.
- Judge bias was checked: the rule-correct answers the judge did not accept (8 gemma, 10 aya)
  are mostly real problems (extra unsupported sentences); even counting all as correct, both
  stay behind qwen.

**Consequence:** with three instruction-tuned generators and one base model compared on the same
contexts, the generator choice (D-029) is no longer a single-model assumption. A larger model
than 8B cannot be tested on this GPU without offloading to the CPU.

## D-038: Streamed answers, marked sources and an answer-model picker in the web UI

**Date:** 2026-12-20

**Decision:** the web UI streams answers (`POST /api/ask/stream`, NDJSON events), can stop an
answer (stop button or Esc, which also stops the Ollama generation), opens cited sources with the
chunk marked in yellow on its PDF page, and lets the user choose which installed Ollama model
writes the answer. Answers can be copied with their source list and a conversation can be
downloaded as Markdown.

**Why:** a 4B model needs 5–10 s per answer; showing the stage ("Belgelerde aranıyor…") and the
text as it is written makes the wait understandable, and a long answer can be stopped. Opening
the cited page was not enough on dense pages (tables, two columns): the mark shows which lines
the answer is based on, so a citation can be checked in seconds. The model picker turns the
generator comparison of D-037 into something a user can see, and `ollama pull <model>` is enough
to add a model; no config or code change.

**How:**
- `OllamaClient.chat_stream` reads Ollama's streamed `/api/chat`; `RAGPipeline.answer_events`
  yields `stage`, `rewritten`, `token` and `done` events. `answer()` is the same code without
  streaming and calls `llm.chat` exactly as before, so evaluation runs are unchanged. The API runs
  the pipeline in a worker thread; when the browser disconnects, the generator is closed between
  events, which closes the HTTP stream to Ollama.
- Marking (`src/rag_assistant/highlight.py`): the chunk text is split into lines, table cells and
  sentences (headings and the title are skipped) and searched on the page with PyMuPDF. Pieces of
  15+ characters are marked wherever found; shorter ones (numbers like "0,50") only next to them,
  so a number repeated elsewhere on the page is not marked. One highlight annotation per PDF;
  0.05–0.16 s on real pages. Only cited sources get a mark (`?hl=<key>`, the key points to a
  server-side registry, so the URL cannot inject text); if anything fails the plain PDF is served.
- Model picker: `GET /api/models` lists installed Ollama chat models (embedding models filtered),
  default first, with notes from `ui.model_notes`. Only the answer-writing model changes; the
  question rewrite and retrieval stay on the evaluated setup. Other models are labelled
  "deneysel"; models over 6 GB are marked slow. The model name is shown under every answer.

**Not done:** downloading models from the UI (a long, large download better done with
`ollama pull`), streaming in the evaluation scripts (latency is measured for whole answers).

## D-039: A follow-up rewrite may not replace the subject the question names

**Date:** 2026-12-20

**Decision:** `choose_query` (`generation/answer.py`) checks the LLM's rewrite of a follow-up
against the names the question gives itself: acronyms (YKS, KTÜ), words with an apostrophe
suffix (Hacettepe'de) and capitalised words after the first (a capitalised first word only when
another capitalised word follows, never "Peki"/"Ya"). Names are compared by their first five
letters, so Turkish suffixes do not matter. The question is used as written if the rewrite
drops one of these names, or if the question moves to a subject the conversation has not
mentioned and the rewrite brings back an acronym of the earlier subject. Otherwise the rewrite is
used as before; an unusable rewrite still falls back to D-035.

**Why:** the 4B rewriter sometimes ignores the prompt's "new topic: keep the question" rule.
On 21 rewrite cases (experiments.md, Phase 17) 4 of 12 topic switches retrieved from the earlier
exam's guide; with the guard all 12 keep their subject and the 9 follow-up/same-subject cases are
untouched. A question that names its subject is standalone, so using it as written cannot lose
context. Rules from Turkish orthography need no extra model call and no extra latency.

**Limits:** carried-over program names are not rejected (they are right for short follow-ups
like "Peki Hacettepe'de?"); a single unsuffixed name at the start of a question is not
recognised.

## D-040: Final delivery details: elliptical follow-ups, PDF scrolling, smoke test

**Date:** 2026-12-20

**Decision:**
- **Elliptical follow-ups.** When the D-039 guard rejects a rewrite and the question is only one
  name plus filler words ("Peki ALES'te?", "Ya KPSS?"), `swap_subject` asks the last earlier
  non-elliptical question with its one missing name replaced ("YKS başvuru ücreti ne kadar?" →
  "ALES başvuru ücreti ne kadar?"). Otherwise, and always with a quote, the question is used as
  written.
- **Cited PDF pages open at the mark.** The source link is
  `…pdf#page=N&navpanes=0&view=FitH,<top>`, where `<top>` is 40 pt above the first highlighted
  rectangle (`highlight_top`). `navpanes=0` hides the thumbnail column so the page is wider.
- **Top bar in a narrow chat column.** The chat column is a CSS size container; below 900 px the
  status text is hidden and the model list is narrower, so the buttons never slide under the
  PDF panel.
- **`scripts/smoke_test.py`** checks a running server against the user guide's examples (cited
  answer from ALES page 26 with `sonuc.osym.gov.tr`; refusal for an off-topic question), with the
  standard library only, so the delivery instructions can be verified in one command.

**Why:** the bare follow-up lost the topic and the answer drifted (experiments.md, "Elliptical
follow-ups": 3/5 → 5/5, no change in the other 21 cases). The highlight was below the fold at
100 % zoom, so users did not see it. The overlap and the smoke test came up while preparing the
user guide and the clean-install test of `prompt.md`.

**Limits:** the scroll position follows the PDF open parameters of Chrome's viewer (FitH top is
measured from the top of the page there); other viewers open the right page without scrolling.
`swap_subject` replaces one name only; questions comparing two subjects are used as written.


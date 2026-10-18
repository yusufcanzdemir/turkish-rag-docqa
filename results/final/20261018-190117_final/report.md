# Results: final

Same 35 questions (25 answerable, 10 unanswerable) in every run. Retrieval rows up to "title" use the five exam guides; rows marked "+guide" add the 775-page placement guide (9x more chunks). Answer metrics: rule-based strict accuracy, judge qwen3.5:9b (relative indicator, kappa about 0.3 against human labels, D-016), unanswerable questions refused, mean time per question.

## Retrieval (answerable questions)

| Config | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MRR@10 | ms |
|---|---|---|---|---|---|---|---|
| dense | 0.60 | 0.76 | 0.84 | 0.92 | 0.86 | 0.70 | 53 |
| BM25 | 0.52 | 0.76 | 0.84 | 0.88 | 0.84 | 0.65 | 1 |
| hybrid | 0.72 | 0.80 | 0.88 | 0.96 | 0.92 | 0.78 | 54 |
| +Qwen3 rerank | 0.72 | 0.88 | 0.88 | 0.92 | 0.90 | 0.79 | 871 |
| structure | 0.64 | 0.84 | 0.84 | 0.96 | 0.93 | 0.75 | 52 |
| title | 0.76 | 0.84 | 0.96 | 0.96 | 0.92 | 0.82 | 50 |
| hybrid +guide | 0.56 | 0.80 | 0.88 | 0.92 | 0.87 | 0.68 | 51 |
| title +guide | 0.76 | 0.88 | 0.96 | 0.96 | 0.92 | 0.82 | 54 |
| final +guide | 0.76 | 0.88 | 0.96 | 0.96 | 0.92 | 0.82 | 57 |

![Retrieval by step](retrieval_progression.png)

## Answers

| Config | Strict acc. (rules) | Answerable refused | Unanswerable refused | Correct (qwen3.5-9b) | Halluc. (qwen3.5-9b) | Correct (human) | Halluc. (human) | Mean s |
|---|---|---|---|---|---|---|---|---|
| dense (P6) | 0.60 | 0.12 | 9/10 | 0.40 | 0.25 | 0.48 | 0.32 | 2.9 |
| hybrid (P7) | 0.64 | 0.08 | 9/10 | 0.52 | 0.20 | – | – | 3.1 |
| +Qwen3 rerank (P8) | 0.52 | 0.08 | 6/10 | 0.44 | 0.20 | – | – | 4.7 |
| hybrid +guide | 0.68 | 0.04 | 6/10 | 0.44 | 0.24 | – | – | 3.2 |
| final +guide | 0.64 | 0.04 | 7/10 | 0.48 | 0.22 | – | – | 3.6 |
| final strict +guide | 0.72 | 0.04 | 7/10 | 0.56 | 0.21 | – | – | 3.5 |

![Correctness vs. answer time](accuracy_vs_latency.png)

Runs: `results/matrix/20261018-150447_phase8_check/runs/20261018-150527_dense-none_retrieval` (dense), `results/matrix/20261018-150447_phase8_check/runs/20261018-150543_bm25-none_retrieval` (BM25), `results/matrix/20261018-150447_phase8_check/runs/20261018-150601_hybrid-none_retrieval` (hybrid), `results/matrix/20261018-150447_phase8_check/runs/20261018-150920_hybrid-qwen_retrieval` (+Qwen3 rerank), `results/matrix/20261018-152959_chunking/runs/20261018-153219_structhead-hybrid_retrieval` (structure), `results/matrix/20261018-153922_chunking_title/runs/20261018-154141_fixedtitle-hybrid_retrieval` (title), `results/matrix/20261018-165724_embedding/runs/20261018-171520_e5large-fixed-hybrid_retrieval` (hybrid +guide), `results/matrix/20261018-165724_embedding/runs/20261018-172111_e5large-fixedtitle-hybrid_retrieval` (title +guide), `results/20261018-183135_final_retrieval` (final +guide), `results/20261017-230058_baseline_answers` (dense (P6)), `results/20261018-143623_hybrid_answers` (hybrid (P7)), `results/20261018-142752_rerank_qwen_answers` (+Qwen3 rerank (P8)), `results/20261018-183627_hybrid_answers` (hybrid +guide), `results/20261018-184138_final_answers` (final +guide), `results/20261018-184642_final_strict_answers` (final strict +guide)

# Comparison: phase8_reranking

## Retrieval (answerable questions)

| Config | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MRR@10 | ms |
|---|---|---|---|---|---|---|---|
| hybrid | 0.72 | 0.80 | 0.88 | 0.96 | 0.92 | 0.78 | 48 |
| rerank_bge | 0.72 | 0.80 | 0.84 | 0.92 | 0.91 | 0.78 | 277 |
| rerank_qwen | 0.72 | 0.88 | 0.88 | 0.92 | 0.90 | 0.79 | 873 |

- **rerank_bge** vs hybrid, first relevant chunk in top 5: gained –; lost q002 (4 → 6)
- **rerank_qwen** vs hybrid, first relevant chunk in top 5: gained –; lost –

![Hit by question type](hit_by_type.png)

## Answers

| Config | Strict acc. (rules) | Answerable refused | Unanswerable refused | Correct (qwen3.5-9b) | Halluc. (qwen3.5-9b) | Correct (human) | Halluc. (human) | Mean s |
|---|---|---|---|---|---|---|---|---|
| hybrid | 0.64 | 0.08 | 9/10 | 0.52 | 0.20 | – | – | 3.1 |
| rerank_bge | 0.72 | 0.04 | 7/10 | 0.48 | 0.27 | – | – | 3.9 |
| rerank_qwen | 0.52 | 0.08 | 6/10 | 0.44 | 0.20 | – | – | 4.7 |

- **rerank_bge** vs hybrid (qwen3.5-9b labels): better q011 (partial → correct), q015 (incorrect → partial), q016 (incorrect → partial), q023 (abstained → partial); worse q020 (correct → partial), q024 (correct → partial), q027 (correct → incorrect), q029 (correct → incorrect)
- **rerank_qwen** vs hybrid (qwen3.5-9b labels): better q006 (partial → correct), q008 (partial → correct), q015 (incorrect → partial), q016 (incorrect → correct), q023 (abstained → partial), q034 (incorrect → correct); worse q013 (correct → partial), q018 (correct → partial), q020 (correct → partial), q022 (partial → abstained), q024 (correct → partial), q025 (correct → partial), q027 (correct → incorrect), q028 (correct → incorrect), q029 (correct → incorrect), q030 (correct → incorrect)

![Correctness vs. answer time](accuracy_vs_latency.png)

Runs: `results/20261018-141102_hybrid_retrieval`, `results/20261018-141207_rerank_bge_retrieval`, `results/20261018-141334_rerank_qwen_retrieval`, `results/20261018-143623_hybrid_answers`, `results/20261018-142353_rerank_bge_answers`, `results/20261018-142752_rerank_qwen_answers`

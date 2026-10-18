# Comparison: phase7_first_comparison

## Retrieval (answerable questions)

| Config | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MRR@10 | ms |
|---|---|---|---|---|---|---|---|
| baseline | 0.60 | 0.76 | 0.80 | 0.88 | 0.82 | 0.69 | 64 |
| bm25_snowball | 0.52 | 0.76 | 0.84 | 0.88 | 0.84 | 0.65 | 1 |
| hybrid | 0.72 | 0.80 | 0.88 | 0.96 | 0.92 | 0.78 | 48 |
| bm25_prefix5 | 0.48 | 0.64 | 0.68 | 0.84 | 0.78 | 0.59 | 1 |
| bm25_nostem | 0.28 | 0.44 | 0.56 | 0.84 | 0.77 | 0.42 | 0 |
| hybrid_k20 | 0.68 | 0.76 | 0.88 | 0.96 | 0.92 | 0.75 | 43 |
| hybrid_k10 | 0.72 | 0.80 | 0.88 | 0.96 | 0.92 | 0.79 | 40 |

- **bm25_snowball** vs baseline, first relevant chunk in top 5: gained q009 (6 → 2), q014 (– → 1), q015 (– → 1), q023 (10 → 2); lost q002 (2 → –), q010 (5 → 8), q026 (1 → –)
- **hybrid** vs baseline, first relevant chunk in top 5: gained q009 (6 → 5), q015 (– → 1), q023 (10 → 3); lost q010 (5 → 6)
- **bm25_prefix5** vs baseline, first relevant chunk in top 5: gained q014 (– → 1), q015 (– → 1), q023 (10 → 2); lost q012 (1 → 6), q019 (1 → 9), q020 (1 → 6), q021 (1 → –), q024 (1 → 7), q026 (1 → –)
- **bm25_nostem** vs baseline, first relevant chunk in top 5: gained q014 (– → 5), q015 (– → 1), q023 (10 → 2), q025 (– → 4); lost q002 (2 → –), q005 (1 → 7), q010 (5 → 8), q012 (1 → 9), q013 (2 → 8), q019 (1 → –), q020 (1 → 8), q022 (1 → 7), q024 (1 → 6), q026 (1 → –)
- **hybrid_k20** vs baseline, first relevant chunk in top 5: gained q009 (6 → 5), q015 (– → 5), q023 (10 → 2); lost q010 (5 → 7)
- **hybrid_k10** vs baseline, first relevant chunk in top 5: gained q009 (6 → 5), q015 (– → 1), q023 (10 → 2); lost q010 (5 → 7)

![Hit by question type](hit_by_type.png)

## Answers

| Config | Strict acc. (rules) | Answerable refused | Unanswerable refused | Correct (qwen3.5-9b) | Halluc. (qwen3.5-9b) | Correct (human) | Halluc. (human) | Mean s |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.60 | 0.12 | 9/10 | 0.40 | 0.25 | 0.48 | 0.32 | 2.9 |
| hybrid | 0.64 | 0.08 | 9/10 | 0.52 | 0.20 | – | – | 2.9 |

- **hybrid** vs baseline (qwen3.5-9b labels): better q002 (partial → correct), q003 (partial → correct), q009 (abstained → partial), q013 (partial → correct), q020 (partial → correct), q024 (partial → correct), q026 (partial → correct), q029 (incorrect → correct); worse q006 (correct → partial), q008 (correct → partial), q011 (correct → partial), q015 (abstained → incorrect), q017 (partial → incorrect), q023 (partial → abstained), q034 (correct → incorrect)

Runs: `results/20261017-225829_baseline_retrieval`, `results/20261018-125236_bm25_snowball_retrieval`, `results/20261018-130345_hybrid_retrieval`, `results/20261018-125203_bm25_prefix5_retrieval`, `results/20261018-125144_bm25_nostem_retrieval`, `results/20261018-130706_hybrid_k20_retrieval`, `results/20261018-130836_hybrid_k10_retrieval`, `results/20261017-230058_baseline_answers`, `results/20261018-131115_hybrid_answers`

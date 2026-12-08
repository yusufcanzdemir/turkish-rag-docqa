# Matrix: final_check

Base config `configs/final_strict.yaml`, eval set `data/eval/questions.yaml`, 123 answerable questions, retrieval only (no follow-up rewriting).

Sliced by tag: big_guide (`no-<tag>` = all other answerable).

| config | chunking | rerank | n | chunks | median_chars | hit@1 | hit@3 | hit@5 | hit@10 | recall@10 | mrr@10 | big_guide n | big_guide hit@5 | big_guide mrr@10 | no-big_guide n | no-big_guide hit@5 | no-big_guide mrr@10 | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixedtitle-none | fixedtitle | none | 123 | 14466 | 915 | 0.50 | 0.66 | 0.76 | 0.79 | 0.74 | 0.59 | 47 | 0.81 | 0.65 | 76 | 0.72 | 0.56 | 72 |
| fixedtitle-bge | fixedtitle | bge | 123 | 14466 | 915 | 0.63 | 0.78 | 0.81 | 0.82 | 0.78 | 0.71 | 47 | **0.87** | **0.78** | 76 | 0.78 | 0.67 | 353 |
| structheadtitle-none | structheadtitle | none | 123 | 12063 | 873 | 0.54 | 0.72 | 0.77 | **0.85** | 0.80 | 0.64 | 47 | 0.83 | 0.75 | 76 | 0.74 | 0.57 | 70 |
| structheadtitle-bge | structheadtitle | bge | 123 | 12063 | 873 | **0.67** | **0.79** | **0.83** | **0.85** | **0.82** | **0.74** | 47 | **0.87** | **0.78** | 76 | **0.80** | **0.72** | 335 |

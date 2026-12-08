# Matrix: phase8_check

Base config `configs/hybrid.yaml`, eval set `data/eval/questions.yaml`, 123 answerable questions, retrieval only (no follow-up rewriting).

Sliced by tag: big_guide (`no-<tag>` = all other answerable).

| config | retrieval | rerank | n | chunks | median_chars | hit@1 | hit@3 | hit@5 | hit@10 | recall@10 | mrr@10 | big_guide n | big_guide hit@5 | big_guide mrr@10 | no-big_guide n | no-big_guide hit@5 | no-big_guide mrr@10 | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense-none | dense | none | 123 | 14466 | 854 | 0.36 | 0.54 | 0.63 | 0.78 | 0.72 | 0.48 | 47 | 0.68 | 0.52 | 76 | 0.61 | 0.45 | 49 |
| dense-bge | dense | bge | 123 | 14466 | 854 | 0.55 | 0.73 | 0.76 | 0.80 | 0.76 | 0.65 | 47 | 0.85 | 0.79 | 76 | **0.71** | 0.56 | 337 |
| dense-qwen | dense | qwen | 123 | 14466 | 854 | 0.50 | 0.66 | 0.72 | 0.77 | 0.73 | 0.59 | 47 | 0.81 | 0.69 | 76 | 0.66 | 0.54 | 1116 |
| bm25-none | bm25 | none | 123 | 14466 | 854 | 0.41 | 0.59 | 0.64 | 0.72 | 0.67 | 0.51 | 47 | 0.77 | 0.61 | 76 | 0.57 | 0.44 | 12 |
| bm25-bge | bm25 | bge | 123 | 14466 | 854 | 0.54 | 0.65 | 0.72 | 0.75 | 0.71 | 0.61 | 47 | 0.85 | 0.78 | 76 | 0.63 | 0.50 | 295 |
| bm25-qwen | bm25 | qwen | 123 | 14466 | 854 | 0.49 | 0.62 | 0.67 | 0.73 | 0.69 | 0.57 | 47 | 0.79 | 0.70 | 76 | 0.59 | 0.48 | 1078 |
| hybrid-none | hybrid | none | 123 | 14466 | 854 | 0.47 | 0.64 | 0.75 | 0.80 | 0.76 | 0.58 | 47 | 0.81 | 0.71 | 76 | **0.71** | 0.50 | 63 |
| hybrid-bge | hybrid | bge | 123 | 14466 | 854 | **0.58** | **0.76** | **0.78** | **0.84** | **0.80** | **0.68** | 47 | **0.89** | **0.83** | 76 | **0.71** | **0.58** | 347 |
| hybrid-qwen | hybrid | qwen | 123 | 14466 | 854 | 0.50 | 0.67 | 0.75 | 0.80 | 0.76 | 0.60 | 47 | 0.85 | 0.71 | 76 | 0.68 | 0.53 | 1142 |

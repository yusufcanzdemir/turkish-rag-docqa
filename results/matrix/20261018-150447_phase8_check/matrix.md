# Matrix: phase8_check

Base config `configs/hybrid.yaml`, eval set `data/eval/questions.yaml`, 25 answerable questions, retrieval only (no follow-up rewriting).

| config | retrieval | rerank | n | hit@1 | hit@3 | hit@5 | hit@10 | recall@10 | mrr@10 | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| dense-none | dense | none | 25 | 0.60 | 0.76 | 0.84 | 0.92 | 0.86 | 0.70 | 53 |
| dense-bge | dense | bge | 25 | **0.72** | 0.80 | 0.84 | 0.92 | 0.88 | 0.78 | 271 |
| dense-qwen | dense | qwen | 25 | **0.72** | **0.88** | **0.88** | 0.92 | 0.88 | **0.80** | 853 |
| bm25-none | bm25 | none | 25 | 0.52 | 0.76 | 0.84 | 0.88 | 0.84 | 0.65 | 1 |
| bm25-bge | bm25 | bge | 25 | 0.68 | 0.80 | 0.84 | 0.88 | 0.87 | 0.75 | 235 |
| bm25-qwen | bm25 | qwen | 25 | 0.64 | 0.84 | 0.84 | 0.88 | 0.87 | 0.73 | 836 |
| hybrid-none | hybrid | none | 25 | **0.72** | 0.80 | **0.88** | **0.96** | **0.92** | 0.78 | 54 |
| hybrid-bge | hybrid | bge | 25 | **0.72** | 0.80 | 0.84 | 0.92 | 0.91 | 0.78 | 276 |
| hybrid-qwen | hybrid | qwen | 25 | **0.72** | **0.88** | **0.88** | 0.92 | 0.90 | 0.79 | 871 |

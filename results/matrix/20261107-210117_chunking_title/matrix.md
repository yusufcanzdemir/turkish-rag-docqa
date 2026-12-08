# Matrix: chunking_title

Base config `configs/hybrid.yaml`, eval set `data/eval/questions.yaml`, 123 answerable questions, retrieval only (no follow-up rewriting).

Sliced by tag: big_guide (`no-<tag>` = all other answerable).

| config | chunking | retrieval | n | chunks | median_chars | hit@1 | hit@3 | hit@5 | hit@10 | recall@10 | mrr@10 | big_guide n | big_guide hit@5 | big_guide mrr@10 | no-big_guide n | no-big_guide hit@5 | no-big_guide mrr@10 | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed-dense | fixed | dense | 123 | 14466 | 854 | 0.36 | 0.54 | 0.63 | 0.78 | 0.72 | 0.48 | 47 | 0.68 | 0.52 | 76 | 0.61 | 0.45 | 47 |
| fixed-bm25 | fixed | bm25 | 123 | 14466 | 854 | 0.41 | 0.59 | 0.64 | 0.72 | 0.67 | 0.51 | 47 | 0.77 | 0.61 | 76 | 0.57 | 0.44 | 12 |
| fixed-hybrid | fixed | hybrid | 123 | 14466 | 854 | 0.47 | 0.64 | 0.75 | 0.80 | 0.76 | 0.58 | 47 | 0.81 | 0.71 | 76 | 0.71 | 0.50 | 56 |
| fixedtitle-dense | fixedtitle | dense | 123 | 14466 | 915 | 0.35 | 0.55 | 0.63 | 0.73 | 0.68 | 0.47 | 47 | 0.64 | 0.46 | 76 | 0.63 | 0.48 | 46 |
| fixedtitle-bm25 | fixedtitle | bm25 | 123 | 14466 | 915 | 0.44 | 0.61 | 0.70 | 0.74 | 0.70 | 0.54 | 47 | 0.77 | 0.64 | 76 | 0.66 | 0.48 | 14 |
| fixedtitle-hybrid | fixedtitle | hybrid | 123 | 14466 | 915 | 0.50 | 0.66 | 0.76 | 0.79 | 0.74 | 0.59 | 47 | 0.81 | 0.65 | 76 | 0.72 | 0.56 | 72 |
| structhead-dense | structhead | dense | 123 | 12063 | 812 | 0.38 | 0.59 | 0.67 | 0.76 | 0.71 | 0.50 | 47 | 0.74 | 0.63 | 76 | 0.62 | 0.42 | 48 |
| structhead-bm25 | structhead | bm25 | 123 | 12063 | 812 | 0.45 | 0.63 | 0.68 | 0.75 | 0.71 | 0.55 | 47 | 0.81 | 0.72 | 76 | 0.61 | 0.44 | 10 |
| structhead-hybrid | structhead | hybrid | 123 | 12063 | 812 | 0.49 | 0.68 | 0.75 | 0.80 | 0.75 | 0.59 | 47 | **0.85** | **0.76** | 76 | 0.68 | 0.49 | 58 |
| structheadtitle-dense | structheadtitle | dense | 123 | 12063 | 873 | 0.42 | 0.61 | 0.68 | 0.78 | 0.72 | 0.53 | 47 | 0.72 | 0.54 | 76 | 0.66 | 0.52 | 51 |
| structheadtitle-bm25 | structheadtitle | bm25 | 123 | 12063 | 873 | 0.46 | 0.66 | 0.71 | 0.77 | 0.72 | 0.57 | 47 | 0.81 | 0.75 | 76 | 0.64 | 0.46 | 11 |
| structheadtitle-hybrid | structheadtitle | hybrid | 123 | 12063 | 873 | **0.54** | **0.71** | **0.77** | **0.85** | **0.80** | **0.64** | 47 | 0.83 | 0.75 | 76 | **0.74** | **0.57** | 61 |

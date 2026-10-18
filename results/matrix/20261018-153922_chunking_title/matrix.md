# Matrix: chunking_title

Base config `configs/hybrid.yaml`, eval set `data/eval/questions.yaml`, 25 answerable questions, retrieval only (no follow-up rewriting).

| config | chunking | retrieval | n | chunks | median_chars | hit@1 | hit@3 | hit@5 | hit@10 | recall@10 | mrr@10 | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed-dense | fixed | dense | 25 | 1640 | 909 | 0.60 | 0.76 | 0.84 | 0.92 | 0.86 | 0.70 | 53 |
| fixed-bm25 | fixed | bm25 | 25 | 1640 | 909 | 0.52 | 0.76 | 0.84 | 0.88 | 0.84 | 0.65 | 1 |
| fixed-hybrid | fixed | hybrid | 25 | 1640 | 909 | 0.72 | 0.80 | 0.88 | **0.96** | 0.92 | 0.78 | 53 |
| fixedtitle-dense | fixedtitle | dense | 25 | 1640 | 960 | 0.64 | 0.80 | 0.88 | 0.92 | 0.85 | 0.74 | 49 |
| fixedtitle-bm25 | fixedtitle | bm25 | 25 | 1640 | 960 | 0.52 | 0.76 | 0.80 | 0.88 | 0.84 | 0.64 | 2 |
| fixedtitle-hybrid | fixedtitle | hybrid | 25 | 1640 | 960 | **0.76** | 0.84 | **0.96** | **0.96** | 0.92 | **0.82** | 50 |
| structhead-dense | structhead | dense | 25 | 1521 | 889 | 0.40 | 0.72 | 0.80 | 0.92 | 0.88 | 0.57 | 47 |
| structhead-bm25 | structhead | bm25 | 25 | 1521 | 889 | 0.52 | 0.72 | 0.92 | 0.92 | 0.88 | 0.64 | 1 |
| structhead-hybrid | structhead | hybrid | 25 | 1521 | 889 | 0.64 | 0.84 | 0.84 | **0.96** | **0.93** | 0.75 | 47 |
| structheadtitle-dense | structheadtitle | dense | 25 | 1521 | 936 | 0.64 | 0.80 | 0.84 | 0.92 | 0.86 | 0.73 | 55 |
| structheadtitle-bm25 | structheadtitle | bm25 | 25 | 1521 | 936 | 0.56 | 0.80 | 0.80 | 0.88 | 0.84 | 0.66 | 2 |
| structheadtitle-hybrid | structheadtitle | hybrid | 25 | 1521 | 936 | 0.64 | **0.88** | 0.92 | **0.96** | **0.93** | 0.76 | 52 |

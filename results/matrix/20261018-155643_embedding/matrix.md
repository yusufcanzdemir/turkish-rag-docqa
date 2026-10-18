# Matrix: embedding

Base config `configs/hybrid.yaml`, eval set `data/eval/questions.yaml`, 25 answerable questions, retrieval only (no follow-up rewriting).

| config | embedding | chunking | retrieval | n | chunks | median_chars | hit@1 | hit@3 | hit@5 | hit@10 | recall@10 | mrr@10 | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e5large-fixed-dense | e5large | fixed | dense | 25 | 1640 | 909 | 0.60 | 0.76 | 0.84 | 0.92 | 0.86 | 0.70 | 40 |
| e5large-fixed-hybrid | e5large | fixed | hybrid | 25 | 1640 | 909 | 0.72 | 0.80 | 0.88 | 0.96 | 0.92 | 0.78 | 41 |
| e5large-fixedtitle-dense | e5large | fixedtitle | dense | 25 | 1640 | 960 | 0.64 | 0.80 | 0.88 | 0.92 | 0.85 | 0.74 | 42 |
| e5large-fixedtitle-hybrid | e5large | fixedtitle | hybrid | 25 | 1640 | 960 | 0.76 | 0.84 | **0.96** | 0.96 | 0.92 | 0.82 | 42 |
| turke5-fixed-dense | turke5 | fixed | dense | 25 | 1640 | 909 | 0.44 | 0.84 | 0.92 | 0.92 | 0.87 | 0.62 | 43 |
| turke5-fixed-hybrid | turke5 | fixed | hybrid | 25 | 1640 | 909 | 0.72 | 0.80 | 0.88 | 0.92 | 0.88 | 0.78 | 49 |
| turke5-fixedtitle-dense | turke5 | fixedtitle | dense | 25 | 1640 | 960 | 0.60 | 0.72 | 0.80 | 0.92 | 0.85 | 0.69 | 47 |
| turke5-fixedtitle-hybrid | turke5 | fixedtitle | hybrid | 25 | 1640 | 960 | **0.80** | 0.88 | 0.92 | 0.96 | 0.91 | 0.85 | 46 |
| bgem3-fixed-dense | bgem3 | fixed | dense | 25 | 1640 | 909 | 0.68 | 0.80 | 0.84 | 0.88 | 0.83 | 0.74 | 39 |
| bgem3-fixed-hybrid | bgem3 | fixed | hybrid | 25 | 1640 | 909 | 0.64 | 0.80 | 0.88 | 0.96 | 0.94 | 0.74 | 43 |
| bgem3-fixedtitle-dense | bgem3 | fixedtitle | dense | 25 | 1640 | 960 | 0.52 | 0.84 | 0.92 | 0.92 | 0.89 | 0.68 | 38 |
| bgem3-fixedtitle-hybrid | bgem3 | fixedtitle | hybrid | 25 | 1640 | 960 | 0.76 | 0.88 | 0.92 | 0.96 | 0.92 | 0.83 | 42 |
| qwen3-fixed-dense | qwen3 | fixed | dense | 25 | 1640 | 909 | 0.52 | 0.72 | 0.76 | 0.88 | 0.82 | 0.64 | 87 |
| qwen3-fixed-hybrid | qwen3 | fixed | hybrid | 25 | 1640 | 909 | 0.56 | 0.76 | 0.84 | 0.92 | 0.89 | 0.68 | 90 |
| qwen3-fixedtitle-dense | qwen3 | fixedtitle | dense | 25 | 1640 | 960 | 0.68 | 0.84 | **0.96** | 0.96 | 0.90 | 0.77 | 96 |
| qwen3-fixedtitle-hybrid | qwen3 | fixedtitle | hybrid | 25 | 1640 | 960 | 0.76 | **0.92** | **0.96** | **1.00** | **0.94** | **0.85** | 96 |

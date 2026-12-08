# Matrix: embedding

Base config `configs/hybrid.yaml`, eval set `data/eval/questions.yaml`, 123 answerable questions, retrieval only (no follow-up rewriting).

Sliced by tag: big_guide (`no-<tag>` = all other answerable).

| config | embedding | chunking | retrieval | n | chunks | median_chars | hit@1 | hit@3 | hit@5 | hit@10 | recall@10 | mrr@10 | big_guide n | big_guide hit@5 | big_guide mrr@10 | no-big_guide n | no-big_guide hit@5 | no-big_guide mrr@10 | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e5large-fixed-dense | e5large | fixed | dense | 123 | 14466 | 854 | 0.36 | 0.54 | 0.63 | 0.78 | 0.72 | 0.48 | 47 | 0.68 | 0.52 | 76 | 0.61 | 0.45 | 51 |
| e5large-fixed-hybrid | e5large | fixed | hybrid | 123 | 14466 | 854 | 0.47 | 0.64 | 0.75 | 0.80 | 0.76 | 0.58 | 47 | 0.81 | 0.71 | 76 | 0.71 | 0.50 | 66 |
| e5large-fixedtitle-dense | e5large | fixedtitle | dense | 123 | 14466 | 915 | 0.35 | 0.55 | 0.63 | 0.73 | 0.68 | 0.47 | 47 | 0.64 | 0.46 | 76 | 0.63 | 0.48 | 50 |
| e5large-fixedtitle-hybrid | e5large | fixedtitle | hybrid | 123 | 14466 | 915 | 0.50 | 0.66 | **0.76** | 0.79 | 0.74 | 0.59 | 47 | 0.81 | 0.65 | 76 | 0.72 | 0.56 | 73 |
| turke5-fixed-dense | turke5 | fixed | dense | 123 | 14466 | 854 | 0.33 | 0.53 | 0.67 | 0.76 | 0.71 | 0.46 | 47 | 0.62 | 0.47 | 76 | 0.70 | 0.45 | 54 |
| turke5-fixed-hybrid | turke5 | fixed | hybrid | 123 | 14466 | 854 | 0.46 | 0.63 | 0.72 | 0.80 | 0.77 | 0.57 | 47 | 0.79 | 0.63 | 76 | 0.67 | 0.53 | 68 |
| turke5-fixedtitle-dense | turke5 | fixedtitle | dense | 123 | 14466 | 915 | 0.39 | 0.55 | 0.67 | 0.76 | 0.71 | 0.50 | 47 | 0.60 | 0.45 | 76 | 0.71 | 0.53 | 51 |
| turke5-fixedtitle-hybrid | turke5 | fixedtitle | hybrid | 123 | 14466 | 915 | 0.50 | 0.68 | **0.76** | **0.84** | 0.79 | 0.60 | 47 | 0.81 | 0.61 | 76 | 0.72 | **0.60** | 66 |
| bgem3-fixed-dense | bgem3 | fixed | dense | 123 | 14466 | 854 | 0.37 | 0.52 | 0.62 | 0.68 | 0.64 | 0.46 | 47 | 0.66 | 0.48 | 76 | 0.59 | 0.45 | 55 |
| bgem3-fixed-hybrid | bgem3 | fixed | hybrid | 123 | 14466 | 854 | 0.41 | 0.59 | 0.69 | 0.80 | 0.77 | 0.53 | 47 | 0.79 | 0.61 | 76 | 0.63 | 0.49 | 69 |
| bgem3-fixedtitle-dense | bgem3 | fixedtitle | dense | 123 | 14466 | 915 | 0.36 | 0.55 | 0.63 | 0.72 | 0.68 | 0.48 | 47 | 0.57 | 0.43 | 76 | 0.66 | 0.50 | 48 |
| bgem3-fixedtitle-hybrid | bgem3 | fixedtitle | hybrid | 123 | 14466 | 915 | 0.43 | 0.67 | 0.73 | 0.80 | 0.77 | 0.56 | 47 | 0.68 | 0.57 | 76 | **0.76** | 0.55 | 65 |
| qwen3-fixed-dense | qwen3 | fixed | dense | 123 | 14466 | 854 | 0.44 | 0.59 | 0.63 | 0.72 | 0.68 | 0.53 | 47 | 0.79 | 0.70 | 76 | 0.54 | 0.43 | 127 |
| qwen3-fixed-hybrid | qwen3 | fixed | hybrid | 123 | 14466 | 854 | 0.46 | 0.66 | 0.73 | 0.76 | 0.72 | 0.56 | 47 | **0.85** | **0.74** | 76 | 0.66 | 0.46 | 162 |
| qwen3-fixedtitle-dense | qwen3 | fixedtitle | dense | 123 | 14466 | 915 | 0.46 | 0.62 | 0.68 | 0.76 | 0.71 | 0.56 | 47 | 0.74 | 0.65 | 76 | 0.64 | 0.50 | 121 |
| qwen3-fixedtitle-hybrid | qwen3 | fixedtitle | hybrid | 123 | 14466 | 915 | **0.52** | **0.70** | **0.76** | 0.83 | **0.79** | **0.62** | 47 | **0.85** | 0.72 | 76 | 0.70 | 0.56 | 121 |

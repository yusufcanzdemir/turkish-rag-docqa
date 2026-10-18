# Matrix: chunking

Base config `configs/hybrid.yaml`, eval set `data/eval/questions.yaml`, 25 answerable questions, retrieval only (no follow-up rewriting).

| config | chunking | retrieval | n | chunks | median_chars | hit@1 | hit@3 | hit@5 | hit@10 | recall@10 | mrr@10 | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed-dense | fixed | dense | 25 | 1640 | 909 | 0.60 | 0.76 | 0.84 | 0.92 | 0.86 | 0.70 | 46 |
| fixed-hybrid | fixed | hybrid | 25 | 1640 | 909 | **0.72** | 0.80 | **0.88** | **0.96** | 0.92 | **0.78** | 49 |
| structure-dense | structure | dense | 25 | 1521 | 871 | 0.48 | 0.76 | 0.84 | 0.88 | 0.84 | 0.63 | 45 |
| structure-hybrid | structure | hybrid | 25 | 1521 | 871 | 0.56 | 0.76 | 0.84 | **0.96** | 0.92 | 0.68 | 54 |
| structhead-dense | structhead | dense | 25 | 1521 | 889 | 0.40 | 0.72 | 0.80 | 0.92 | 0.88 | 0.57 | 51 |
| structhead-hybrid | structhead | hybrid | 25 | 1521 | 889 | 0.64 | 0.84 | 0.84 | **0.96** | **0.93** | 0.75 | 52 |
| semantic-dense | semantic | dense | 25 | 1560 | 856 | 0.52 | 0.72 | 0.80 | 0.92 | 0.86 | 0.65 | 53 |
| semantic-hybrid | semantic | hybrid | 25 | 1560 | 856 | 0.56 | **0.88** | **0.88** | **0.96** | **0.93** | 0.70 | 48 |

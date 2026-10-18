# Abstention signals: phase8

AUC: probability that a random answerable question scores higher than a random unanswerable one (0.5 = chance). Loss-free threshold: the lowest answerable score; unanswerable questions below it are refused without losing an answerable one.

| Run | Signal | AUC | Loss-free threshold | Unanswerable caught |
|---|---|---|---|---|
| rerank_bge | dense cosine | 0.720 | 0.807 | 2/10 |
| rerank_bge | reranker | 0.816 | 0.087 | 5/10 |
| rerank_qwen | dense cosine | 0.724 | 0.807 | 3/10 |
| rerank_qwen | reranker | 0.828 | 0.053 | 2/10 |

![rerank_bge_dense_cosine](rerank_bge_dense_cosine.png)
![rerank_bge_reranker](rerank_bge_reranker.png)
![rerank_qwen_dense_cosine](rerank_qwen_dense_cosine.png)
![rerank_qwen_reranker](rerank_qwen_reranker.png)

Runs: `results/20261018-141207_rerank_bge_retrieval`, `results/20261018-141334_rerank_qwen_retrieval`

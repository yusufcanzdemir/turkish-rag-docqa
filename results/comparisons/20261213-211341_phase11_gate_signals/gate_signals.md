# Abstention signals: phase11

AUC: probability that a random answerable question scores higher than a random unanswerable one (0.5 = chance). Loss-free threshold: the lowest answerable score; unanswerable questions below it are refused without losing an answerable one.

| Run | Signal | AUC | Loss-free threshold | Unanswerable caught |
|---|---|---|---|---|
| final_struct_rerank | dense cosine | 0.681 | 0.771 | 0/25 |
| final_struct_rerank | reranker | 0.774 | 0.000 | 0/25 |
| bilge_embed | dense cosine | 0.584 | 0.244 | 1/25 |
| bilge_embed | reranker | 0.774 | 0.000 | 0/25 |

![bilge_embed_dense_cosine](bilge_embed_dense_cosine.png)
![bilge_embed_reranker](bilge_embed_reranker.png)
![final_struct_rerank_dense_cosine](final_struct_rerank_dense_cosine.png)
![final_struct_rerank_reranker](final_struct_rerank_reranker.png)

Runs: `results/20261213-195915_final_struct_rerank_retrieval`, `results/20261213-200036_bilge_embed_retrieval`

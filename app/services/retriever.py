from app.db.bm25_index import BM25Index
from app.db.vector_store import VectorStore
from app.models.schemas import SourceCitation
from app.services.embedder import EmbeddingService


class HybridRetriever:
    """混合检索：向量相似度 + BM25 关键词，RRF 融合排序。"""

    def __init__(self, vector_store: VectorStore, bm25: BM25Index, embedder: EmbeddingService):
        self.vector_store = vector_store
        self.bm25 = bm25
        self.embedder = embedder

    async def search(self, query: str, top_k: int = 5) -> list[SourceCitation]:
        if not query.strip():
            return []

        query_emb = await self.embedder.embed_query(query)
        vector_results = self.vector_store.search(query_emb, top_k * 2)
        bm25_results = self.bm25.search(query, top_k * 2)

        # RRF 融合
        merged = rrf_fusion(vector_results, bm25_results, k=60)
        merged = merged[:top_k]

        return [
            SourceCitation(
                content=text,
                document_title=meta.get("document_title", "unknown"),
                chunk_index=meta.get("chunk_index", 0),
                score=round(score, 4),
            )
            for _, text, score, meta in merged
        ]

    def needs_rewrite(self, results: list[SourceCitation], threshold: float = 0.3) -> bool:
        """判断检索结果是否需要 query rewrite。"""
        if not results:
            return True
        return results[0].score < threshold


def rrf_fusion(
    vector_results: list[tuple[str, str, float, dict]],
    bm25_results: list[tuple[str, str, float, dict]],
    k: int = 60,
) -> list[tuple[str, str, float, dict]]:
    """
    Reciprocal Rank Fusion。
    对每个结果按 rank 计算 RRF 分数：score = 1/(k + rank)。
    """
    scores: dict[str, tuple[str, str, float, dict, float]] = {}
    for rank, (cid, text, vs, meta) in enumerate(vector_results):
        rrf = 1.0 / (k + rank + 1)
        scores[cid] = (cid, text, vs, meta, rrf)

    for rank, (cid, text, bs, meta) in enumerate(bm25_results):
        rrf = 1.0 / (k + rank + 1)
        if cid in scores:
            _, text, vs, meta, prev = scores[cid]
            scores[cid] = (cid, text, vs, meta, prev + rrf)
        else:
            scores[cid] = (cid, text, bs, meta, rrf)

    merged = sorted(scores.values(), key=lambda x: x[4], reverse=True)
    return [(cid, text, orig_score, meta) for cid, text, orig_score, meta, _ in merged]

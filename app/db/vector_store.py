import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name="knowledge_base",
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
    ):
        self.collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

    def search(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[tuple[str, str, float, dict]]:
        """
        返回 [(chunk_id, text, score, metadata), ...]
        score 是 cosine 距离，越小越相似。转为相似度 = 1 - distance。
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        if not results["ids"] or not results["ids"][0]:
            return []
        items: list[tuple[str, str, float, dict]] = []
        for i in range(len(results["ids"][0])):
            cid = results["ids"][0][i]
            doc = results["documents"][0][i] if results["documents"] else ""
            dist = results["distances"][0][i] if results["distances"] else 0.0
            meta = results["metadatas"][0][i] if results["metadatas"] else {}
            score = 1.0 - dist  # cosine distance → similarity
            items.append((cid, doc, score, meta))
        return items

    def delete_by_document(self, document_id: str):
        """删除指定文档的所有 chunks。"""
        existing = self.collection.get(
            where={"document_id": document_id},
            include=[],
        )
        if existing["ids"]:
            self.collection.delete(ids=existing["ids"])

    def count(self) -> int:
        return self.collection.count()

    def get_document_chunk_count(self, document_id: str) -> int:
        existing = self.collection.get(
            where={"document_id": document_id},
            include=[],
        )
        return len(existing["ids"])

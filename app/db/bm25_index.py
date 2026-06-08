import jieba
from rank_bm25 import BM25Okapi


class BM25Index:
    """基于 rank_bm25 的 BM25 关键词索引，内存存储。"""

    def __init__(self):
        self.corpus: list[dict] = []  # [{"id": str, "text": str, "meta": dict}, ...]
        self.bm25: BM25Okapi | None = None
        self._tokenized: list[list[str]] = []

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return list(jieba.cut(text))

    def _rebuild(self):
        if not self.corpus:
            self.bm25 = None
            self._tokenized = []
            return
        self._tokenized = [self.tokenize(doc["text"]) for doc in self.corpus]
        self.bm25 = BM25Okapi(self._tokenized)

    def add(self, chunk_id: str, text: str, metadata: dict):
        self.corpus.append({"id": chunk_id, "text": text, "meta": metadata})
        self._rebuild()

    def add_batch(self, items: list[tuple[str, str, dict]]):
        for cid, text, meta in items:
            self.corpus.append({"id": cid, "text": text, "meta": meta})
        self._rebuild()

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, str, float, dict]]:
        if self.bm25 is None:
            return []
        tokenized = self.tokenize(query)
        scores = self.bm25.get_scores(tokenized)
        # 归一化分数
        max_score = max(scores) if max(scores) > 0 else 1.0
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        results: list[tuple[str, str, float, dict]] = []
        for idx, raw_score in indexed:
            doc = self.corpus[idx]
            results.append((doc["id"], doc["text"], raw_score / max_score, doc["meta"]))
        return results

    def remove_by_document(self, document_id: str):
        self.corpus = [d for d in self.corpus if d["meta"].get("document_id") != document_id]
        self._rebuild()

    def __len__(self) -> int:
        return len(self.corpus)

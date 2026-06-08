import hashlib
from typing import Protocol

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.models.schemas import ChunkSample, ChunkStrategy, CompareResult, StrategyResult


class EmbedderProtocol(Protocol):
    """chunker 需要的 embedding 接口，避免循环导入。"""

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class ChunkingService:
    def __init__(self, embedder: EmbedderProtocol | None = None):
        self.embedder = embedder

    def chunk(self, text: str, strategy: ChunkStrategy) -> list[str]:
        if strategy == ChunkStrategy.FIXED:
            return fixed_chunk(text, 500, 50)
        elif strategy == ChunkStrategy.SEMANTIC:
            if self.embedder is None:
                raise ValueError("Semantic chunking requires an embedder")
            return semantic_chunk(text, self.embedder)
        elif strategy == ChunkStrategy.RECURSIVE:
            return recursive_chunk(text, 800, 100)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def compare(self, text: str) -> CompareResult:
        results: list[StrategyResult] = []
        for strategy in ChunkStrategy:
            try:
                chunks = self.chunk(text, strategy)
            except ValueError:
                continue  # 没有 embedder 时跳过 semantic
            sizes = [len(c) for c in chunks]
            samples = [
                ChunkSample(index=i, content=c[:200], char_count=len(c))
                for i, c in enumerate(chunks[:5])
            ]
            results.append(
                StrategyResult(
                    strategy=strategy,
                    chunk_count=len(chunks),
                    avg_chunk_size=sum(sizes) / len(sizes) if sizes else 0,
                    min_chunk_size=min(sizes) if sizes else 0,
                    max_chunk_size=max(sizes) if sizes else 0,
                    samples=samples,
                )
            )
        return CompareResult(text_length=len(text), results=results)


# ── 固定长度分块 ────────────────────────────────────────────

def fixed_chunk(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


# ── 语义分块 ────────────────────────────────────────────────

def _split_sentences(text: str) -> list[str]:
    import re
    return [s.strip() for s in re.split(r"(?<=[。！？.!?])\s*", text) if s.strip()]


def semantic_chunk(
    text: str, embedder: EmbedderProtocol, threshold: float = 0.5
) -> list[str]:
    sentences = _split_sentences(text)
    if len(sentences) <= 1:
        return [text] if text else []
    embeddings = embedder.embed_texts(sentences)
    chunks: list[str] = []
    current = [sentences[0]]
    for i in range(1, len(sentences)):
        sim = _cosine(embeddings[i - 1], embeddings[i])
        if sim < threshold:
            chunks.append(" ".join(current))
            current = [sentences[i]]
        else:
            current.append(sentences[i])
    if current:
        chunks.append(" ".join(current))
    return chunks


# ── 递归分块 ────────────────────────────────────────────────

def recursive_chunk(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )
    return splitter.split_text(text)


# ── 工具函数 ────────────────────────────────────────────────

def chunk_id(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:16]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)

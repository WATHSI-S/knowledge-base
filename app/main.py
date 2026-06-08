import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.db.vector_store import VectorStore
from app.db.bm25_index import BM25Index
from app.services.embedder import EmbeddingService
from app.services.chunker import ChunkingService
from app.services.retriever import HybridRetriever
from app.services.generator import Generator
from app.services.agent import AgenticRAG

from app.api.documents import router as doc_router, init_doc_api
from app.api.chat import router as chat_router, init_chat_api
from app.api.compare import router as compare_router, init_compare_api


class SyncEmbedAdapter:
    """将 async EmbeddingService 适配为同步接口，供 ChunkingService 使用。"""

    def __init__(self, async_service: EmbeddingService):
        self._s = async_service

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return asyncio.run(self._s.embed_texts(texts))

    def embed_query(self, text: str) -> list[float]:
        return asyncio.run(self._s.embed_query(text))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 初始化所有服务
    embedder = EmbeddingService()
    chunker = ChunkingService(embedder=SyncEmbedAdapter(embedder))
    vector_store = VectorStore()
    bm25 = BM25Index()
    retriever = HybridRetriever(vector_store, bm25, embedder)
    generator = Generator()
    agent = AgenticRAG(retriever, generator, embedder)

    # 注入到路由
    init_doc_api(vector_store, bm25, embedder, chunker)
    init_chat_api(agent)
    init_compare_api(chunker)

    # 从 Chroma 恢复 BM25 索引
    _rebuild_bm25_from_chroma(vector_store, bm25)

    yield


app = FastAPI(
    title="个人知识库 AI 问答系统",
    description="RAG 全链路：分块 → Embedding → 混合检索 → Agentic RAG → SSE 流式输出",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(doc_router)
app.include_router(chat_router)
app.include_router(compare_router)
app.mount("/static", StaticFiles(directory="app/static"), name="static")


def _rebuild_bm25_from_chroma(vector_store: VectorStore, bm25: BM25Index):
    """从 Chroma 恢复 BM25 索引（用于重启后）。"""
    if vector_store.count() == 0:
        return
    all_data = vector_store.collection.get(include=["documents", "metadatas"])
    if not all_data["ids"]:
        return
    items = [
        (cid, doc, meta)
        for cid, doc, meta in zip(all_data["ids"], all_data["documents"] or [], all_data["metadatas"] or [])
    ]
    bm25.add_batch(items)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=True)

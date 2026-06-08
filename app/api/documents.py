import json
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.models.schemas import (
    ChunkStrategy,
    DocumentInfo,
    DocumentList,
    KnowledgeStats,
    SourceType,
    new_id,
)
from app.services.embedder import EmbeddingService
from app.services.loader import DocumentLoader
from app.services.chunker import ChunkingService, chunk_id
from app.db.vector_store import VectorStore
from app.db.bm25_index import BM25Index

router = APIRouter(prefix="/api/documents", tags=["documents"])

DATA_DIR = Path("data")
VECTOR_STORE: VectorStore | None = None
BM25: BM25Index | None = None
EMBEDDER: EmbeddingService | None = None
CHUNKER: ChunkingService | None = None

# 内存文档索引（生产应换 SQLite）
_docs: dict[str, DocumentInfo] = {}
_doc_file = Path("data/documents.json")


def _load_docs():
    global _docs
    if _doc_file.exists():
        _docs = {
            k: DocumentInfo(**v) for k, v in json.loads(_doc_file.read_text("utf-8")).items()
        }


def _save_docs():
    _doc_file.write_text(
        json.dumps({k: v.model_dump() for k, v in _docs.items()}, ensure_ascii=False, indent=2),
        "utf-8",
    )


_load_docs()


def init_doc_api(
    vector_store: VectorStore,
    bm25: BM25Index,
    embedder: EmbeddingService,
    chunker: ChunkingService,
):
    global VECTOR_STORE, BM25, EMBEDDER, CHUNKER
    VECTOR_STORE = vector_store
    BM25 = bm25
    EMBEDDER = embedder
    CHUNKER = chunker


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    assert VECTOR_STORE and BM25 and EMBEDDER and CHUNKER, "not initialized"

    # 判断文件类型
    filename = file.filename or "unknown"
    ext = Path(filename).suffix.lower()
    if ext == ".md":
        source_type = SourceType.MARKDOWN
        dest_dir = DATA_DIR / "markdown"
    elif ext == ".pdf":
        source_type = SourceType.PDF
        dest_dir = DATA_DIR / "pdfs"
    else:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    file_path = dest_dir / filename
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    title, text = await DocumentLoader.load(source_type, str(file_path))
    doc_id = new_id()
    chunks = CHUNKER.chunk(text, ChunkStrategy.RECURSIVE)

    if not chunks:
        raise HTTPException(400, "Document produced no chunks")

    # Embed + store
    chunk_ids = [chunk_id(c) for c in chunks]
    embeddings = await EMBEDDER.embed_texts(chunks)
    metadatas = [
        {"document_id": doc_id, "document_title": title, "chunk_index": i}
        for i in range(len(chunks))
    ]
    VECTOR_STORE.add_chunks(chunk_ids, chunks, embeddings, metadatas)
    BM25.add_batch([(cid, c, m) for cid, c, m in zip(chunk_ids, chunks, metadatas)])

    doc_info = DocumentInfo(
        id=doc_id,
        title=title,
        source_type=source_type,
        file_path=str(file_path),
        chunk_count=len(chunks),
    )
    _docs[doc_id] = doc_info
    _save_docs()

    return doc_info


@router.post("/import-url")
async def import_url(url: str):
    assert VECTOR_STORE and BM25 and EMBEDDER and CHUNKER, "not initialized"

    title, text = await DocumentLoader.load(SourceType.URL, url)
    doc_id = new_id()
    chunks = CHUNKER.chunk(text, ChunkStrategy.RECURSIVE)

    if not chunks:
        raise HTTPException(400, "URL content produced no chunks")

    chunk_ids = [chunk_id(c) for c in chunks]
    embeddings = await EMBEDDER.embed_texts(chunks)
    metadatas = [
        {"document_id": doc_id, "document_title": title, "chunk_index": i}
        for i in range(len(chunks))
    ]
    VECTOR_STORE.add_chunks(chunk_ids, chunks, embeddings, metadatas)
    BM25.add_batch([(cid, c, m) for cid, c, m in zip(chunk_ids, chunks, metadatas)])

    doc_info = DocumentInfo(
        id=doc_id,
        title=title,
        source_type=SourceType.URL,
        file_path=url,
        chunk_count=len(chunks),
    )
    _docs[doc_id] = doc_info
    _save_docs()

    return doc_info


@router.get("")
async def list_documents() -> DocumentList:
    return DocumentList(documents=list(_docs.values()), total=len(_docs))


@router.delete("/{doc_id}")
async def delete_document(doc_id: str):
    assert VECTOR_STORE and BM25, "not initialized"
    if doc_id not in _docs:
        raise HTTPException(404, "Document not found")
    VECTOR_STORE.delete_by_document(doc_id)
    BM25.remove_by_document(doc_id)
    del _docs[doc_id]
    _save_docs()
    return {"ok": True}


@router.get("/stats")
async def get_stats() -> KnowledgeStats:
    by_type: dict[str, int] = {}
    for d in _docs.values():
        by_type[d.source_type.value] = by_type.get(d.source_type.value, 0) + 1
    total_chunks = VECTOR_STORE.count() if VECTOR_STORE else 0
    return KnowledgeStats(
        total_documents=len(_docs),
        total_chunks=total_chunks,
        by_source_type=by_type,
    )

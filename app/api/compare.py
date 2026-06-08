from fastapi import APIRouter

from app.models.schemas import CompareRequest, CompareResult
from app.services.chunker import ChunkingService

router = APIRouter(prefix="/api/compare", tags=["compare"])

_chunker: ChunkingService | None = None


def init_compare_api(chunker: ChunkingService):
    global _chunker
    _chunker = chunker


@router.post("/chunking")
async def compare_chunking(req: CompareRequest) -> CompareResult:
    assert _chunker, "not initialized"
    return _chunker.compare(req.text)

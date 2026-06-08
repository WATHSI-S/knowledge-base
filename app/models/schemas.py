from datetime import datetime
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, Field


def new_id() -> str:
    return uuid4().hex[:12]


class SourceType(str, Enum):
    MARKDOWN = "markdown"
    PDF = "pdf"
    URL = "url"


class ChunkStrategy(str, Enum):
    FIXED = "fixed"
    SEMANTIC = "semantic"
    RECURSIVE = "recursive"


# --- Document ---

class DocumentInfo(BaseModel):
    id: str = Field(default_factory=new_id)
    title: str
    source_type: SourceType
    file_path: str = ""
    chunk_count: int = 0
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())


class DocumentList(BaseModel):
    documents: list[DocumentInfo]
    total: int


# --- Chat ---

class ChatRequest(BaseModel):
    message: str
    conversation_id: str = "default"
    top_k: int = 5


class SourceCitation(BaseModel):
    content: str
    document_title: str
    chunk_index: int
    score: float


class ChatChunk(BaseModel):
    type: str  # "token" | "sources" | "done" | "error"
    data: str = ""
    sources: list[SourceCitation] = []


class ChatMessage(BaseModel):
    role: str  # "user" | "assistant"
    content: str
    sources: list[SourceCitation] = []
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class ConversationHistory(BaseModel):
    conversation_id: str
    messages: list[ChatMessage] = []


# --- Compare ---

class CompareRequest(BaseModel):
    text: str
    strategies: list[ChunkStrategy] = []


class ChunkSample(BaseModel):
    index: int
    content: str
    char_count: int


class StrategyResult(BaseModel):
    strategy: ChunkStrategy
    chunk_count: int
    avg_chunk_size: float
    min_chunk_size: int
    max_chunk_size: int
    samples: list[ChunkSample] = []


class CompareResult(BaseModel):
    text_length: int
    results: list[StrategyResult]


# --- Stats ---

class KnowledgeStats(BaseModel):
    total_documents: int
    total_chunks: int
    by_source_type: dict[str, int]

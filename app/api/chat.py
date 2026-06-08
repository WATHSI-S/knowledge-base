from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.models.schemas import ChatRequest, ConversationHistory, ChatMessage
from app.services.agent import AgenticRAG

router = APIRouter(prefix="/api/chat", tags=["chat"])

_agent: AgenticRAG | None = None


def init_chat_api(agent: AgenticRAG):
    global _agent
    _agent = agent


@router.post("")
async def chat(req: ChatRequest):
    assert _agent, "not initialized"
    return StreamingResponse(
        _agent.answer_stream(req.message, req.conversation_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/history/{conversation_id}")
async def get_history(conversation_id: str) -> ConversationHistory:
    assert _agent, "not initialized"
    messages = _agent.get_history(conversation_id)
    return ConversationHistory(conversation_id=conversation_id, messages=messages)

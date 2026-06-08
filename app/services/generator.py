import json
from typing import AsyncGenerator

from openai import AsyncOpenAI

from app.config import settings
from app.models.schemas import ChatMessage, SourceCitation


SYSTEM_PROMPT = """你是一个个人知识库助手。根据提供的知识库内容回答问题。

规则：
1. 只使用提供的知识库内容回答，不要编造信息
2. 如果知识库内容不足以回答问题，诚实说明
3. 回答时标注引用来源（用 [1], [2] 等标记对应提供的文档片段）
4. 保持回答简洁、准确
5. 如果用户的问题与知识库无关，礼貌引导用户上传相关文档"""


class Generator:
    def __init__(self):
        self.client = AsyncOpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
        self.model = settings.llm_model

    def _build_context(self, sources: list[SourceCitation]) -> str:
        parts: list[str] = []
        for i, s in enumerate(sources, 1):
            parts.append(f"[{i}] 来源: {s.document_title}\n{s.content}")
        return "\n\n".join(parts)

    def _build_history(self, history: list[ChatMessage], max_turns: int = 6) -> list[dict]:
        recent = history[-max_turns * 2 :]  # 每轮 = user + assistant
        return [{"role": m.role, "content": m.content} for m in recent]

    async def generate_sse(
        self,
        query: str,
        sources: list[SourceCitation],
        history: list[ChatMessage],
    ) -> AsyncGenerator[str, None]:
        context = self._build_context(sources)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content": f"知识库内容：\n{context}"},
            *self._build_history(history),
            {"role": "user", "content": query},
        ]

        # 先发送引用来源
        sources_json = json.dumps(
            [s.model_dump() for s in sources], ensure_ascii=False
        )
        yield f"data: {json.dumps({'type': 'sources', 'data': '', 'sources': sources_json})}\n\n"

        try:
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
                temperature=0.3,
                max_tokens=2048,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    token = delta.content
                    payload = json.dumps({"type": "token", "data": token}, ensure_ascii=False)
                    yield f"data: {payload}\n\n"

            # 完成信号
            yield f"data: {json.dumps({'type': 'done', 'data': ''})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"

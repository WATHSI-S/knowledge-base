import json
from dataclasses import dataclass, field
from typing import Annotated

from langgraph.graph import StateGraph, END
from openai import AsyncOpenAI

from app.config import settings
from app.models.schemas import ChatMessage, SourceCitation
from app.services.embedder import EmbeddingService
from app.services.generator import Generator
from app.services.retriever import HybridRetriever


REWRITE_PROMPT = """你是一个查询改写助手。用户的原始问题在知识库中没有找到足够相关的文档。

请改写用户的查询以获得更好的检索结果。你可以：
1. 扩展缩写和专业术语
2. 换一种表述方式
3. 将复杂问题拆分为更简单的问题
4. 提取关键词

原始查询：{query}

请输出改写后的查询（直接输出新查询，不要解释）："""


@dataclass
class AgentState:
    query: str
    conversation_id: str
    history: list[ChatMessage] = field(default_factory=list)
    sources: list[SourceCitation] = field(default_factory=list)
    rewritten_query: str = ""
    rewrite_count: int = 0
    answer: str = ""
    error: str = ""


class AgenticRAG:
    """Agentic RAG: 检索不足时自动改写 Query，带来源追溯。"""

    MAX_REWRITES = 2

    def __init__(
        self,
        retriever: HybridRetriever,
        generator: Generator,
        embedder: EmbeddingService,
    ):
        self.retriever = retriever
        self.generator = generator
        self.embedder = embedder
        self.rewrite_client = AsyncOpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
        self.history_store: dict[str, list[ChatMessage]] = {}
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(AgentState)

        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("decide", self._decide)
        workflow.add_node("rewrite", self._rewrite_query)
        workflow.add_node("generate", self._generate)

        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "decide")
        workflow.add_conditional_edges(
            "decide",
            self._route,
            {"rewrite": "rewrite", "generate": "generate", "error": END},
        )
        workflow.add_edge("rewrite", "retrieve")
        workflow.add_edge("generate", END)

        return workflow.compile()

    async def answer(self, query: str, conversation_id: str = "default") -> str:
        history = self.history_store.get(conversation_id, [])
        initial_state = AgentState(
            query=query,
            conversation_id=conversation_id,
            history=history,
        )
        result = await self.graph.ainvoke(initial_state)
        return json.dumps({
            "answer": result.get("answer", ""),
            "sources": [s.model_dump() for s in result.get("sources", [])],
            "rewritten_query": result.get("rewritten_query", ""),
        }, ensure_ascii=False)

    async def answer_stream(
        self, query: str, conversation_id: str = "default"
    ):
        """流式返回 SSE 事件。"""
        history = self.history_store.get(conversation_id, [])
        state = AgentState(query=query, conversation_id=conversation_id, history=history)

        # retrieve → decide → (rewrite → retrieve) loop → generate
        state = await self._retrieve(state)
        state = self._decide(state)

        while state.rewritten_query and state.rewrite_count < self.MAX_REWRITES:
            state = await self._rewrite_query(state)
            state = await self._retrieve(state)
            state = self._decide(state)

        if state.error:
            yield f"data: {json.dumps({'type': 'error', 'data': state.error})}\n\n"
            return

        # 保存历史
        user_msg = ChatMessage(role="user", content=query)
        self._add_history(conversation_id, user_msg)

        full_answer = ""
        async for event in self.generator.generate_sse(
            query=state.rewritten_query or query,
            sources=state.sources,
            history=state.history,
        ):
            yield event
            # 收集 answer 文本用于保存历史
            try:
                data = json.loads(event.removeprefix("data: ").strip())
                if data.get("type") == "token":
                    full_answer += data["data"]
            except json.JSONDecodeError:
                pass

        assistant_msg = ChatMessage(
            role="assistant", content=full_answer, sources=state.sources
        )
        self._add_history(conversation_id, assistant_msg)

    async def _retrieve(self, state: AgentState) -> AgentState:
        search_query = state.rewritten_query or state.query
        state.sources = await self.retriever.search(search_query)
        return state

    def _decide(self, state: AgentState) -> AgentState:
        if not state.sources or state.sources[0].score < settings.retrieval_threshold:
            if state.rewrite_count >= self.MAX_REWRITES:
                state.error = "检索不到相关内容，请尝试上传更多相关文档。"
            # else: 需要 rewrite，路由到 rewrite 节点
        return state

    async def _rewrite_query(self, state: AgentState) -> AgentState:
        resp = await self.rewrite_client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {
                    "role": "user",
                    "content": REWRITE_PROMPT.format(query=state.query),
                }
            ],
            temperature=0.3,
            max_tokens=200,
        )
        state.rewritten_query = resp.choices[0].message.content.strip()
        state.rewrite_count += 1
        return state

    async def _generate(self, state: AgentState) -> AgentState:
        full = ""
        async for event in self.generator.generate_sse(
            query=state.rewritten_query or state.query,
            sources=state.sources,
            history=state.history,
        ):
            try:
                data = json.loads(event.removeprefix("data: ").strip())
                if data.get("type") == "token":
                    full += data["data"]
            except json.JSONDecodeError:
                pass
        state.answer = full

        user_msg = ChatMessage(role="user", content=state.query)
        assistant_msg = ChatMessage(role="assistant", content=full, sources=state.sources)
        self._add_history(state.conversation_id, user_msg)
        self._add_history(state.conversation_id, assistant_msg)
        return state

    def _route(self, state: AgentState) -> str:
        if state.error:
            return "error"
        if not state.sources or state.sources[0].score < settings.retrieval_threshold:
            if state.rewrite_count < self.MAX_REWRITES:
                return "rewrite"
            return "error"
        return "generate"

    def _add_history(self, conversation_id: str, msg: ChatMessage):
        if conversation_id not in self.history_store:
            self.history_store[conversation_id] = []
        self.history_store[conversation_id].append(msg)

    def get_history(self, conversation_id: str) -> list[ChatMessage]:
        return self.history_store.get(conversation_id, [])

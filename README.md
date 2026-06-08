# 个人知识库 + AI 问答系统

基于 RAG 全链路的个人知识库问答系统，支持多格式文档导入、混合检索、Agentic RAG 和 SSE 流式输出。

## 技术栈

Python · FastAPI · LangChain · LangGraph · ChromaDB · BM25 · SSE

## 架构

```
文档(MD/PDF/URL) → 分块(3种策略) → Embedding → Chroma + BM25
                                                    ↓
用户提问 → Agentic RAG(Query改写) → 混合检索(RRF) → LLM生成 → SSE流式输出
```

## 快速开始

### 1. 安装依赖

```bash
pip install -e .
```

### 2. 配置 API

```bash
cp .env.example .env
# 编辑 .env 填入 OPENAI_API_KEY 等信息
```

支持任何 OpenAI 兼容 API（OpenAI / DeepSeek / 通义千问 / 智谱 等）。

### 3. 启动

```bash
uvicorn app.main:app --reload
```

访问 http://localhost:8000/static/index.html

### 4. 使用

1. 上传 Markdown 或 PDF 文档
2. 导入网页 URL
3. 在聊天框中提问
4. 点击左下角 **Compare** 按钮对比三种分块策略

## API 文档

启动后访问 http://localhost:8000/docs 查看 Swagger UI。

| 端点 | 说明 |
|------|------|
| `POST /api/documents/upload` | 上传文件(MD/PDF) |
| `POST /api/documents/import-url` | 导入网页 |
| `GET /api/documents` | 文档列表 |
| `DELETE /api/documents/{id}` | 删除文档 |
| `POST /api/chat` | SSE 流式聊天 |
| `GET /api/chat/history/{id}` | 对话历史 |
| `POST /api/compare/chunking` | 分块策略对比 |
| `GET /api/documents/stats` | 知识库统计 |

## 核心功能

### 三种分块策略对比

| 策略 | 原理 | 适用场景 |
|------|------|---------|
| 固定长度 | 按字符数切分 + overlap | 通用场景 |
| 语义分块 | 计算相邻句子 embedding 相似度切分 | 语义连贯性要求高 |
| 递归分块 | 按分隔符优先级递归切分 | 结构化文档 |

### 混合检索 + RRF 融合

- **BM25 关键词检索**：精确匹配关键词
- **向量相似度检索**：语义相似匹配
- **RRF 融合**：对两种排序结果加权合并

### Agentic RAG

检索置信度不足时自动改写 Query（扩展缩写、换说法、拆分复合问题），二次检索后生成答案。所有答案附来源引用。

### SSE 流式输出

答案逐 token 流式返回，支持对话历史多轮追问。

## 项目亮点

- RAG 全链路实现：分块 → Embedding → 检索 → 重排序 → 生成
- 三种分块策略可量化对比
- LangGraph 建模 Agentic RAG 决策流程
- 混合检索提升召回率
- 无外部服务依赖（ChromaDB 本地持久化）

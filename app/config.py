from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    openai_api_key: str = "sk-placeholder"
    openai_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"
    host: str = "0.0.0.0"
    port: int = 8000

    # ChromaDB
    chroma_persist_dir: str = "./chroma_data"

    # Retrieval
    default_top_k: int = 5
    retrieval_threshold: float = 0.3  # 相似度低于此值触发 query rewrite

    # Chunking
    fixed_chunk_size: int = 500
    fixed_chunk_overlap: int = 50
    recursive_chunk_size: int = 800
    recursive_chunk_overlap: int = 100


settings = Settings()

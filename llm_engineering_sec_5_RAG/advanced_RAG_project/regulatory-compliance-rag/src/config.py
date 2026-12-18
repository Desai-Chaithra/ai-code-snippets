from pathlib import Path 
from typing import Literal
from pydantic import Field 
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """Central configuration for the 12-stage Regulatory Compliance RAG Assistant."""
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    ## providers
    llm_provider: Literal["openai","local"] = Field(default="openai")
    embedding_provider: Literal["openai","local"] = Field(default="openai")

    # OpenAI Settings
    openai_api_key: str | None=Field(default=None)
    openai_chat_model: str = Field(default="gpt-4o-mini")
    openai_embedding_model: str = Field(default="text-embeddin-3-small")

    # local model settings
    local_embedding_model: str = Field(default="all-MiniLM-L6-v2")
    local_reranker_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    local_llm_base_url: str = Field(default="http://localhost:11434/v1")
    local_llm_model: str = Field(default="llama3.2")

    # paths
    raw_circulars_dir: Path = Field(default=Path("data/raw_circulars"))
    chroma_persist_dir: Path = Field(default=Path("data/storage/chroma_db"))
    chroma_collection_name: str = Field(default="indian_regulatory_circulars")
    telemetry_log_path: Path = Field(default=Path("data/storage/telemetry.jsonl"))
    sample_eval_path: Path = Field(default=Path("data/sample_eval_dataset.json"))

    # chunking, retrieval and synthesis
    chunk_size_chars: int = Field(default=1200, ge=200, le=8000)
    chunk_overlap_chars: int = Field(default=200, ge=0, le=2000)
    top_k_retrieval: int = Field(default=8, ge=1, le=50)
    top_k_rerank: int = Field(default=4, ge=1, le=20)
    max_context_chars: int = Field(default=6000, ge=500, le=50000)
    min_faithfulness_threshold: float = Field(default=0.70, ge=0.0, le=1.0)

    # Gradio server
    gradio_server_name: str = Field(default="127.0.0.1")
    gradio_server_port: int = Field(default=7860, ge=1024, le=65535)

    def ensure_directories(self) -> None:
        self.raw_circulars_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.telemetry_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.sample_eval_path.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()


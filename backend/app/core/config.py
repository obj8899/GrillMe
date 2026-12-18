"""Application configuration settings using Pydantic Settings."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT_ENV_PATH = Path(__file__).resolve().parents[3] / ".env"


class Settings(BaseSettings):
    """Central configuration for GrillMe backend."""

    model_config = SettingsConfigDict(
        env_file=(str(_ROOT_ENV_PATH), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Project metadata
    project_name: str = "GrillMe Backend API"
    version: str = "0.1.0"
    description: str = "AI-powered mock technical interviewer for a developer's own GitHub projects"

    # Runtime environment
    environment: str = "development"
    debug: bool = True

    # Server binding
    host: str = "127.0.0.1"
    port: int = 8000

    # Cross-Origin Resource Sharing
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    # Ingestion & GitHub Configuration
    github_token: str | None = None
    github_api_base: str = "https://api.github.com"
    max_repo_size_bytes: int = 50 * 1024 * 1024  # 50 MB
    max_file_count: int = 500
    max_file_size_bytes: int = 100 * 1024  # 100 KB
    chunk_size_lines: int = 50
    chunk_overlap_lines: int = 10

    # RAG & ChromaDB Configuration (v1 strictly uses local ONNX all-MiniLM-L6-v2, 384 dims)
    chroma_persist_directory: str = "data/chroma"
    chroma_collection_name: str = "grillme_code_chunks"
    embedding_model_name: str = "all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    embedding_batch_size: int = 64
    retrieval_default_top_k: int = 5

    # Interview & LangGraph Checkpointer Configuration
    checkpoint_db_path: str = "data/checkpoints/interviews.sqlite"
    interview_default_max_turns: int = 5
    interview_max_follow_ups: int = 2
    interview_engine_mode: str = "auto"  # 'auto' (Gemini when key set), 'gemini', or 'mock'
    question_generation_max_retries: int = 1
    question_generation_timeout_seconds: float = 20.0

    # Evaluation Architecture Configuration (V1 freeze: deterministic default; shadow diagnostic)
    evaluation_mode: str = "deterministic"  # 'deterministic' or 'shadow' (hybrid deferred)
    semantic_evaluation_timeout_seconds: float = 15.0
    semantic_evaluation_max_retries: int = 1
    semantic_evaluation_max_output_tokens: int = 1024
    semantic_evaluation_routing_policy: str = "selective"  # 'selective' or 'benchmark_all'

    # Gemini LLM & Intelligence Configuration
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_timeout_seconds: float = 30.0
    gemini_max_retries: int = 3
    knowledge_profile_cache_dir: str = "data/cache/profiles"


settings = Settings()

"""Runtime configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "hipaa"
    postgres_user: str = "hipaa"
    postgres_password: str = "change-me"
    pool_min_size: int = 1  # asyncpg pool lower bound (idle connections kept warm)
    pool_max_size: int = 10  # asyncpg pool upper bound (parallel connection cap)

    chat_api_key: str = ""
    chat_base_url: str = "https://openrouter.ai/api/v1"
    chat_model: str = "google/gemini-3-flash-preview"

    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "qwen/qwen3-embedding-8b"
    embedding_dim: int = 4096
    embedding_batch_size: int = 64

    max_chunk_tokens: int = 600  # upper bound on tokens per chunk when splitting a section
    tiktoken_encoding: str = "cl100k_base"  # tokenizer used to measure chunk size

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    ontologies_dir: Path = Path("/app/ontologies")  # ingest writes toc_overall.json / toc_<part>.json here
    prompts_storage_dir: Path = REPO_ROOT / "algo" / "prompt_manager" / "storage"  # YAML prompt templates

    schema_sql_path: Path = REPO_ROOT / "core" / "sql" / "schema.sql"  # applied by /admin/init-db

    top_k_vec: int = 12  # hits per vector query before RRF fusion
    top_k_fts: int = 12  # hits per FTS query before RRF fusion
    top_k_final: int = 8  # passages forwarded to the LLM after fusion + filters
    neighbor_radius: int = 1  # +-N adjacent chunks (by ord) fetched around each hit for context
    rrf_k: int = 60  # Reciprocal Rank Fusion constant; higher = flatter score curve
    history_window: int = 4  # prior chat turns used for query planning and answer generation
    chat_language: str = "en"  # language branch of the prompt templates to render

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def queries_dir(self) -> Path:
        return self.schema_sql_path.parent / "queries"

    @property
    def vector_search_sql_path(self) -> Path:
        return self.queries_dir / "vector_search.sql"

    @property
    def fts_search_sql_path(self) -> Path:
        return self.queries_dir / "fts_search.sql"

    @property
    def chunks_by_ord_sql_path(self) -> Path:
        return self.queries_dir / "chunks_by_ord.sql"

    @property
    def truncate_chunks_sql_path(self) -> Path:
        return self.queries_dir / "truncate_chunks.sql"

    @property
    def insert_chunks_sql_path(self) -> Path:
        return self.queries_dir / "insert_chunks.sql"

    @property
    def toc_overall_path(self) -> Path:
        return self.ontologies_dir / "toc_overall.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

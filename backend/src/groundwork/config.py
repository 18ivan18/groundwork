"""Application settings, loaded from the environment and `.env`."""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Every value here has a matching entry in `.env.example`; a test keeps the two in sync."""

    # `.env` lives at the repo root because docker compose reads it from there too. Paths are
    # relative to the working directory, so list both places a developer runs commands from.
    # hide_input_in_errors: a validation error would otherwise echo raw values, keys included.
    model_config = SettingsConfigDict(
        env_file=("../.env", ".env"), extra="ignore", hide_input_in_errors=True
    )

    # Providers, models, each task's chain and prices: conf/models.yaml. Only keys live here.
    models_file: Path = Path("./conf/models.yaml")
    # Versioned prompt files (prompts/loader.py). Relative to backend/, like conf/.
    prompts_dir: Path = Path("./prompts")
    # SecretStr keeps keys out of logs and tracebacks: repr() prints asterisks.
    llm_api_key: SecretStr = SecretStr("")
    anthropic_api_key: SecretStr = SecretStr("")
    # Thinking models spend this budget on reasoning too, so it is well above a short answer.
    llm_max_tokens: int = 4096
    llm_timeout_seconds: float = 60.0

    embedding_provider: Literal["fastembed", "sentence_transformers"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "cpu"
    # Query vectors kept in memory per API worker, by model and text, so a repeated question skips
    # the embedding model. A few KB each.
    query_embedding_cache_size: Annotated[int, Field(ge=1)] = 1024

    # Postgres with pgvector: `docker compose up db` serves this one.
    database_url: str = "postgresql://groundwork:groundwork@localhost:5434/groundwork"
    data_dir: Path = Path("./data")
    # What eval/ wrote, for the lab's evaluation screens. They are empty without it: the Docker
    # image has no eval/, so compose mounts it read-only.
    eval_dir: Path = Path("./eval")
    users_file: Path = Path("./conf/users.yaml")
    chunk_tokens: int = 400
    chunk_overlap: int = 60
    retrieval_candidates: int = 20
    # Passages given to the answer model, of the `rerank_candidates` re-ranked (D34).
    top_k: int = 8
    rrf_k: int = 60
    # Empty turns re-ranking off. Re-ranks the top RERANK_CANDIDATES passages after fusion.
    reranker_model: str = "jinaai/jina-reranker-v1-tiny-en"
    rerank_candidates: int = 20
    min_relevance: float = 0.58
    # Who runs the agent: "graph" (LangGraph, agent/graph/) can pause for approval; "supervisor" is
    # the same graph with a researcher and a writer; "loop" (agent/loop.py) can't pause, so it
    # only drafts tickets.
    agent_engine: Literal["graph", "supervisor", "loop"] = "graph"
    # The agent's limits (agent/loop.py): whichever it reaches first ends the run without an
    # answer. CONTEXT_TOKENS is about what one of its model calls is shown.
    agent_max_steps: Annotated[int, Field(ge=1, le=20)] = 8
    agent_token_budget: int = 40_000
    agent_context_tokens: int = 6_000
    agent_timeout_seconds: float = 180.0
    # The MCP server over stdio acts as this user (mcp_server.py). Over HTTP the token says who.
    mcp_user: str = ""
    max_upload_mb: int = 20
    # NoDecode: pydantic-settings would otherwise parse list fields as JSON and reject a plain URL.
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173"]

    sec_user_agent: str = ""

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # jsonl writes every span to TRACES_FILE; console prints them; none records nothing.
    traces_exporter: Literal["jsonl", "console", "none"] = "jsonl"
    # Empty: DATA_DIR/traces/spans.jsonl.
    traces_file: Path | None = None

    @field_validator("cors_origins", mode="before")
    @classmethod
    def split_comma_separated(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("traces_file", mode="before")
    @classmethod
    def empty_is_unset(cls, value: object) -> object:
        return None if value == "" else value

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        """Fail at startup with a clear message, not on an analyst's first question."""
        if self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_TOKENS")
        return self

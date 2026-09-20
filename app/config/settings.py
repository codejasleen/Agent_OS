"""Application configuration.

All runtime configuration flows through a single validated `Settings` object.
Nothing in the codebase reads `os.environ` directly - that keeps the set of
tunable knobs discoverable and makes tests able to swap configuration wholesale.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, computed_field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

#: pydantic-settings JSON-decodes complex types (list, dict) read from the
#: environment *before* field validators run. That would reject the
#: comma-separated syntax documented in .env.example, so list fields opt out of
#: that decoding and are parsed by `_parse_csv` instead.
CsvList = Annotated[list[str], NoDecode]

#: Same reason: we parse this ourselves so a malformed value produces an error
#: naming the variable, rather than a generic SettingsError.
JsonMapping = Annotated[dict[str, str], NoDecode]

ProviderName = Literal["anthropic", "openai", "gemini"]
EmbeddingProviderName = Literal["openai", "gemini", "hash"]
SearchProviderName = Literal["tavily", "serper", "duckduckgo"]


def _csv_list(value: str | list[str] | None) -> list[str]:
    """Parse a comma-separated env var into a clean list."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [part.strip() for part in value.split(",") if part.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------------------------------------------------------------- app
    app_name: str = "AgentOS"
    environment: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = True
    log_level: str = "INFO"
    log_format: Literal["console", "json"] = "console"

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: CsvList = Field(default_factory=lambda: ["http://localhost:5173"])

    # ----------------------------------------------------------- database
    database_url: str = "postgresql+asyncpg://agentos:agentos@localhost:5432/agentos"

    # ---------------------------------------------------------------- llm
    llm_provider: ProviderName = "anthropic"
    llm_model: str = "claude-opus-5"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 8000
    llm_timeout_s: float = 120.0

    planner_model: str | None = None
    executor_model: str | None = None
    judge_model: str | None = None

    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    google_api_key: str | None = None

    # --------------------------------------------------------- embeddings
    embedding_provider: EmbeddingProviderName = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # -------------------------------------------------------------- agent
    agent_max_steps: int = 40
    agent_max_consecutive_failures: int = 3
    agent_step_timeout_s: float = 180.0
    agent_max_replans: int = 4

    # ---------------------------------------------------------- workspace
    workspace_root: Path = Path("./data/workspaces")
    upload_root: Path = Path("./data/uploads")

    # -------------------------------------------------------- permissions
    permission_overrides: JsonMapping = Field(default_factory=dict)

    # -------------------------------------------------------------- web
    web_search_provider: SearchProviderName = "duckduckgo"
    tavily_api_key: str | None = None
    serper_api_key: str | None = None
    web_fetch_timeout_s: float = 30.0
    web_max_content_chars: int = 40_000

    # ----------------------------------------------------------- browser
    browser_headless: bool = True
    #: When set, Chromium runs with a persistent profile at this path, so
    #: cookies and logged-in sessions survive across tasks and restarts. Leave
    #: unset for the default throwaway context (a clean profile every task).
    #:
    #: AgentOS stores no credentials: you sign in by hand once in this profile
    #: and the browser keeps its own session cookies, exactly as a normal
    #: browser does. Treat the directory as sensitive - it holds live sessions.
    browser_user_data_dir: str | None = None
    #: Leave the browser session alive after a task completes successfully, so
    #: the final page stays on screen in the dashboard's browser panel. The
    #: session is then closed explicitly - by the user, by the next task that
    #: needs the slot, or at shutdown.
    #:
    #: Applies in headless mode too: the panel renders the session from
    #: server-side screenshots, so "visible" does not mean a desktop window.
    #: Cancelled and failed runs always release, unchanged.
    browser_keep_open: bool = False
    #: How long an element map stays trustworthy. Past this, a browser action
    #: that names an index re-observes and re-finds its element by identity
    #: first. A measured run acted on a 94-second-old index and failed; the
    #: agent's think time is minutes, a dynamic page's layout lasts seconds.
    browser_observation_ttl_s: float = 10.0
    #: Rank the 60 observed elements by usefulness (landmark ancestry,
    #: affordance, label quality) instead of taking the first 60 in document
    #: order. Set false to fall back to the document-order prefix without a
    #: code change, should a real run regress.
    browser_rank_elements: bool = True
    #: JPEG quality for the live browser stream (CDP screencast). 60 keeps a
    #: 1280x800 frame around 60KB, which is comfortable on localhost while
    #: staying legible for reading page text.
    browser_stream_quality: int = 60
    browser_timeout_ms: int = 30_000
    browser_max_sessions: int = 4
    #: 1440 rather than 1280: below roughly 1313px YouTube (and other app-shell
    #: sites) render their navigation drawer as a modal overlay with a
    #: full-viewport scrim, which intercepts every click on the page behind it.
    #: A wider viewport lets such sites dock their navigation instead.
    browser_viewport_width: int = 1440
    browser_viewport_height: int = 800
    browser_allowed_domains: CsvList = Field(default_factory=list)
    browser_blocked_domains: CsvList = Field(default_factory=list)

    # ------------------------------------------------------------ python
    python_timeout_s: float = 30.0
    python_memory_mb: int = 512
    python_max_output_chars: int = 20_000

    # ------------------------------------------------------------- email
    email_dry_run: bool = True
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_username: str | None = None
    smtp_password: str | None = None
    smtp_use_tls: bool = True
    email_from: str = "agentos@example.com"
    email_from_name: str = "AgentOS"

    # ------------------------------------------------------- validators
    @field_validator("browser_user_data_dir", mode="before")
    @classmethod
    def _blank_dir_is_unset(cls, value: object) -> object:
        """Treat an empty or whitespace value as unset.

        `BROWSER_USER_DATA_DIR=` in a .env file must mean "not configured", not
        "use the current directory as a browser profile".
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value.strip() if isinstance(value, str) else value

    @field_validator("cors_origins", "browser_allowed_domains", "browser_blocked_domains", mode="before")
    @classmethod
    def _parse_csv(cls, v: object) -> list[str]:
        return _csv_list(v)  # type: ignore[arg-type]

    @field_validator("permission_overrides", mode="before")
    @classmethod
    def _parse_permission_overrides(cls, v: object) -> dict[str, str]:
        if not v:
            return {}
        if isinstance(v, dict):
            return {str(k): str(val).upper() for k, val in v.items()}
        try:
            parsed = json.loads(str(v))
        except json.JSONDecodeError as exc:  # pragma: no cover - config error path
            raise ValueError(f"PERMISSION_OVERRIDES must be valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("PERMISSION_OVERRIDES must be a JSON object")
        return {str(k): str(val).upper() for k, val in parsed.items()}

    @field_validator("workspace_root", "upload_root", mode="before")
    @classmethod
    def _as_path(cls, v: object) -> Path:
        return Path(str(v)).expanduser()

    # ------------------------------------------------------- derived
    @computed_field  # type: ignore[prop-decorator]
    @property
    def database_url_sync(self) -> str:
        """psycopg3 URL for the LangGraph Postgres checkpointer."""
        return self.database_url.replace("+asyncpg", "").replace(
            "postgresql://", "postgresql://"
        )

    def model_for(self, role: Literal["planner", "executor", "judge"]) -> str:
        override = {
            "planner": self.planner_model,
            "executor": self.executor_model,
            "judge": self.judge_model,
        }[role]
        return override or self.llm_model

    def api_key_for(self, provider: ProviderName) -> str | None:
        return {
            "anthropic": self.anthropic_api_key,
            "openai": self.openai_api_key,
            "gemini": self.google_api_key,
        }[provider]

    def ensure_directories(self) -> None:
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.upload_root.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton. Clear the cache in tests to override."""
    return Settings()

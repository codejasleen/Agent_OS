"""Configuration loading tests.

Regression cover for a real defect: pydantic-settings JSON-decodes complex
types (list, dict) read from the environment *before* field validators run, so
the comma-separated syntax documented in `.env.example` raised
`SettingsError` on startup. Every fresh clone would have failed to boot.
"""

from __future__ import annotations

import pytest

from app.config.settings import Settings

ENV_TEMPLATE = """\
LLM_PROVIDER=gemini
LLM_MODEL=gemini-2.5-flash
DATABASE_URL=postgresql+asyncpg://u:p@localhost:5432/db
CORS_ORIGINS={cors}
BROWSER_ALLOWED_DOMAINS={allowed}
BROWSER_BLOCKED_DOMAINS={blocked}
PERMISSION_OVERRIDES={overrides}
"""


def write_env(tmp_path, **values):
    defaults = {
        "cors": "http://localhost:5173,http://localhost:3000",
        "allowed": "",
        "blocked": "",
        "overrides": "{}",
    }
    defaults.update(values)
    path = tmp_path / ".env"
    path.write_text(ENV_TEMPLATE.format(**defaults), encoding="utf-8")
    return path


def test_comma_separated_lists_parse_from_dotenv(tmp_path):
    settings = Settings(_env_file=write_env(tmp_path))

    assert settings.cors_origins == [
        "http://localhost:5173",
        "http://localhost:3000",
    ]
    assert settings.llm_provider == "gemini"
    assert settings.llm_model == "gemini-2.5-flash"


def test_empty_list_values_become_empty_lists(tmp_path):
    settings = Settings(_env_file=write_env(tmp_path))
    assert settings.browser_allowed_domains == []
    assert settings.browser_blocked_domains == []


def test_whitespace_around_list_entries_is_stripped(tmp_path):
    settings = Settings(
        _env_file=write_env(tmp_path, allowed=" example.com , foo.org ,, bar.net ")
    )
    assert settings.browser_allowed_domains == ["example.com", "foo.org", "bar.net"]


def test_single_value_list_parses(tmp_path):
    settings = Settings(_env_file=write_env(tmp_path, cors="https://app.example.com"))
    assert settings.cors_origins == ["https://app.example.com"]


def test_permission_overrides_parse_from_json(tmp_path):
    settings = Settings(
        _env_file=write_env(
            tmp_path, overrides='{"create_file":"approval","send_email":"BLOCKED"}'
        )
    )
    assert settings.permission_overrides == {
        "create_file": "APPROVAL",
        "send_email": "BLOCKED",
    }


def test_malformed_permission_overrides_are_rejected_clearly(tmp_path):
    with pytest.raises(Exception, match="valid JSON|PERMISSION_OVERRIDES"):
        Settings(_env_file=write_env(tmp_path, overrides="not json"))


def test_shipped_example_env_is_loadable(tmp_path):
    """`.env.example` must actually work when copied to `.env`."""
    import shutil
    from pathlib import Path

    source = Path(".env.example")
    assert source.exists(), ".env.example is missing"

    target = tmp_path / ".env"
    shutil.copy(source, target)

    settings = Settings(_env_file=target)
    # The values documented in the example file survive a round trip.
    assert settings.cors_origins == ["http://localhost:5173", "http://localhost:3000"]
    assert settings.permission_overrides == {}
    assert settings.agent_max_steps == 40


def test_model_role_overrides_fall_back_to_the_default_model():
    # `_env_file=None` isolates from the local .env: with per-role models
    # configured there, EXECUTOR_MODEL would otherwise override `llm_model`
    # and this would assert against the developer's own configuration.
    settings = Settings(
        _env_file=None, database_url="x", llm_model="m",
        planner_model=None, executor_model=None, judge_model=None,
    )
    assert settings.model_for("planner") == "m"
    assert settings.model_for("executor") == "m"

    settings = Settings(
        _env_file=None, database_url="x", llm_model="m",
        planner_model="bigger", executor_model=None, judge_model=None,
    )
    assert settings.model_for("planner") == "bigger"
    assert settings.model_for("executor") == "m"


def test_configured_role_models_are_used():
    """Per-role overrides must actually take effect when set."""
    settings = Settings(
        _env_file=None,
        database_url="x",
        llm_model="base",
        planner_model="planner-model",
        executor_model="executor-model",
        judge_model="judge-model",
    )
    assert settings.model_for("planner") == "planner-model"
    assert settings.model_for("executor") == "executor-model"
    assert settings.model_for("judge") == "judge-model"


def test_api_key_lookup_is_provider_scoped():
    settings = Settings(
        _env_file=None,
        database_url="x", google_api_key="g", openai_api_key="o", anthropic_api_key="a",
    )
    assert settings.api_key_for("gemini") == "g"
    assert settings.api_key_for("openai") == "o"
    assert settings.api_key_for("anthropic") == "a"


def test_sync_database_url_drops_the_async_driver():
    settings = Settings(_env_file=None, database_url="postgresql+asyncpg://u:p@h:5432/d")
    assert "+asyncpg" not in settings.database_url_sync
    assert settings.database_url_sync.startswith("postgresql://")

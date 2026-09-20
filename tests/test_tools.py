"""Tool layer tests: schemas, validation, execution, sandboxing, idempotency."""

from __future__ import annotations

import pytest

from app.tools.base import Permission, ToolErrorCode
from app.tools.python_exec import StaticCheckError, check_source

# ------------------------------------------------------------------ schemas


def test_every_tool_exposes_a_valid_schema(registry, policy):
    import json

    for tool in registry.all():
        spec = tool.spec(effective_permission=policy.permission_for(tool.name))
        assert spec.name == tool.name
        assert spec.description.strip(), f"{tool.name} has no description"
        assert spec.parameters["type"] == "object"
        json.dumps(spec.parameters)  # must survive the wire


def test_schemas_have_no_unresolved_refs(registry):
    """Providers differ on `$ref` support, so we inline before sending."""
    import json

    for tool in registry.all():
        blob = json.dumps(tool.spec().parameters)
        assert "$ref" not in blob, f"{tool.name} leaks a $ref"
        assert "$defs" not in blob, f"{tool.name} leaks $defs"


def test_approval_tools_announce_themselves_to_the_model(registry, policy):
    spec = registry.require("send_email").spec(effective_permission=Permission.APPROVAL)
    assert "HUMAN APPROVAL REQUIRED" in spec.description


def test_blocked_tools_are_absent_from_the_model_menu(registry, policy):
    exposed = {tool.name for tool in registry.exposed(policy)}
    assert "delete_file" not in exposed
    assert "execute_shell_command" not in exposed
    # ...but they remain registered, so a call to one is refused explicitly.
    assert registry.get("delete_file") is not None


# --------------------------------------------------------------- validation


@pytest.mark.asyncio
async def test_invalid_arguments_return_a_typed_error(registry, tool_context):
    result = await registry.require("create_csv").run(tool_context, {"path": "x.csv"})
    assert not result.ok
    assert result.error.code is ToolErrorCode.INVALID_ARGUMENTS
    # The schema is handed back so the model can correct itself.
    assert "schema" in (result.error.detail or {})
    assert result.error.recovery_hint


@pytest.mark.asyncio
async def test_unexpected_exception_becomes_an_error_result(registry, tool_context, monkeypatch):
    """A tool bug must not propagate out of `Tool.run` and kill the graph."""
    tool = registry.require("list_files")

    async def boom(ctx, args):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(tool, "execute", boom)
    result = await tool.run(tool_context, {})
    assert not result.ok
    assert result.error.code is ToolErrorCode.EXECUTION_ERROR
    assert "kaboom" in result.error.message


@pytest.mark.asyncio
async def test_retryable_failures_are_retried_then_reported(registry, tool_context, monkeypatch):
    from app.tools.base import ToolFailure

    tool = registry.require("web_search")
    attempts = {"n": 0}

    async def flaky(ctx, args):
        attempts["n"] += 1
        raise ToolFailure("upstream down", code=ToolErrorCode.UPSTREAM_ERROR, retryable=True)

    monkeypatch.setattr(tool, "execute", flaky)
    monkeypatch.setattr(type(tool), "max_attempts", 3)

    result = await tool.run(tool_context, {"query": "x"})
    assert not result.ok
    assert attempts["n"] == 3, "retry policy did not run the configured attempts"


@pytest.mark.asyncio
async def test_non_retryable_failure_is_not_retried(registry, tool_context, monkeypatch):
    from app.tools.base import ToolFailure

    tool = registry.require("web_search")
    attempts = {"n": 0}

    async def bad(ctx, args):
        attempts["n"] += 1
        raise ToolFailure("nope", code=ToolErrorCode.NOT_FOUND, retryable=False)

    monkeypatch.setattr(tool, "execute", bad)
    result = await tool.run(tool_context, {"query": "x"})
    assert not result.ok
    assert attempts["n"] == 1


# ----------------------------------------------------------------- files


@pytest.mark.asyncio
async def test_file_tools_write_real_files(registry, tool_context, workspace):
    result = await registry.require("create_csv").run(
        tool_context,
        {"path": "data.csv", "rows": [{"a": 1, "b": "x"}, {"a": 2}], "description": "d"},
    )
    assert result.ok
    content = workspace.read_text("data.csv")
    assert content.splitlines()[0] == "a,b"
    # Missing values become empty cells rather than failing the whole write.
    assert content.splitlines()[2] == "2,"
    assert result.artifacts[0].relative_path == "data.csv"


@pytest.mark.asyncio
async def test_create_file_refuses_to_clobber(registry, tool_context, workspace):
    await registry.require("create_file").run(
        tool_context, {"path": "a.txt", "content": "first"}
    )
    result = await registry.require("create_file").run(
        tool_context, {"path": "a.txt", "content": "second"}
    )
    assert not result.ok
    assert workspace.read_text("a.txt") == "first"


@pytest.mark.asyncio
async def test_file_tools_cannot_escape_the_workspace(registry, tool_context):
    result = await registry.require("write_file").run(
        tool_context, {"path": "../../escaped.txt", "content": "x"}
    )
    assert not result.ok
    assert result.error.code is ToolErrorCode.UNSAFE_INPUT


@pytest.mark.asyncio
async def test_blocked_tool_refused_even_when_called_directly(
    registry, tool_context, workspace
):
    workspace.write_text("target.txt", "data")
    result = await registry.require("delete_file").run(tool_context, {"path": "target.txt"})
    assert not result.ok
    assert result.error.code is ToolErrorCode.PERMISSION_DENIED
    assert workspace.exists("target.txt")


# ------------------------------------------------- browser launch options


def _fake_playwright(captured: dict, *, existing_pages: int = 0):
    """A stand-in Playwright recording how the browser was launched.

    Covers both paths: `launch()` + `new_context()` (throwaway profile) and
    `launch_persistent_context()` (persistent profile).
    """

    class FakePage:
        def is_closed(self):
            return False

    class FakeContext:
        def __init__(self, pages=None):
            self.pages = pages if pages is not None else []

        def set_default_timeout(self, ms):
            captured["timeout_ms"] = ms

        async def new_page(self):
            captured["new_page_called"] = captured.get("new_page_called", 0) + 1
            return FakePage()

        async def close(self):
            return None

    class FakeBrowser:
        async def new_context(self, **kwargs):
            captured["context"] = kwargs
            return FakeContext()

        async def close(self):
            return None

    class FakeChromium:
        async def launch(self, **kwargs):
            captured["launch"] = kwargs
            return FakeBrowser()

        async def launch_persistent_context(self, user_data_dir, **kwargs):
            captured["persistent_dir"] = str(user_data_dir)
            captured["persistent_kwargs"] = kwargs
            return FakeContext(pages=[FakePage() for _ in range(existing_pages)])

    class FakePlaywright:
        chromium = FakeChromium()

        async def stop(self):
            return None

    class FakeStarter:
        async def start(self):
            return FakePlaywright()

    return lambda: FakeStarter()


# ------------------------------------------- persistent browser profile


@pytest.mark.asyncio
async def test_unset_user_data_dir_keeps_the_throwaway_launch(settings, monkeypatch):
    """Default behaviour must be byte-for-byte what it was before."""
    from app.services.browser import BrowserSession

    assert settings.browser_user_data_dir is None
    captured: dict = {}
    monkeypatch.setattr("playwright.async_api.async_playwright", _fake_playwright(captured))

    session = BrowserSession("t", settings)
    try:
        await session.start()
        assert "launch" in captured, "the standard launch path was not used"
        assert "persistent_dir" not in captured, "unexpectedly used a persistent profile"
        assert "context" in captured, "a fresh context should be created"
        assert session.is_open is True
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_configured_user_data_dir_uses_a_persistent_context(
    settings, tmp_path, monkeypatch
):
    """A configured profile must reach `launch_persistent_context`."""
    from app.services.browser import BrowserSession

    profile = tmp_path / "browser-profile"
    settings.browser_user_data_dir = str(profile)
    captured: dict = {}
    monkeypatch.setattr("playwright.async_api.async_playwright", _fake_playwright(captured))

    session = BrowserSession("t", settings)
    try:
        await session.start()

        assert "persistent_dir" in captured, "persistent context was not used"
        assert captured["persistent_dir"] == str(profile)
        assert "launch" not in captured, "the throwaway launch path was also taken"
        # The profile directory is created so first run does not fail.
        assert profile.exists()
        assert session.is_open is True
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_persistent_profile_reuses_an_existing_tab(settings, tmp_path, monkeypatch):
    """A persistent profile reopens its tabs; we must not stack a new one."""
    from app.services.browser import BrowserSession

    settings.browser_user_data_dir = str(tmp_path / "profile")
    captured: dict = {}
    monkeypatch.setattr(
        "playwright.async_api.async_playwright",
        _fake_playwright(captured, existing_pages=1),
    )

    session = BrowserSession("t", settings)
    try:
        await session.start()
        assert captured.get("new_page_called") is None, "opened a redundant tab"
        assert session.is_open is True
    finally:
        await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("headless", [True, False])
async def test_headless_setting_applies_to_the_persistent_path_too(
    settings, tmp_path, headless, monkeypatch
):
    """Headed/headless must behave identically on both launch paths."""
    from app.services.browser import BrowserSession

    settings.browser_user_data_dir = str(tmp_path / "profile")
    settings.browser_headless = headless
    captured: dict = {}
    monkeypatch.setattr("playwright.async_api.async_playwright", _fake_playwright(captured))

    session = BrowserSession("t", settings)
    try:
        await session.start()
        kwargs = captured["persistent_kwargs"]
        assert kwargs["headless"] is headless
        assert kwargs["viewport"] == {
            "width": settings.browser_viewport_width,
            "height": settings.browser_viewport_height,
        }
        assert captured["timeout_ms"] == settings.browser_timeout_ms
    finally:
        await session.close()


@pytest.mark.parametrize("raw", ["", "   "])
def test_blank_user_data_dir_is_treated_as_unset(tmp_path, raw):
    """`BROWSER_USER_DATA_DIR=` must not mean "profile in the cwd"."""
    from app.config.settings import Settings

    env = tmp_path / ".env"
    env.write_text(
        "DATABASE_URL=postgresql+asyncpg://u:p@h:5432/d\n"
        f"BROWSER_USER_DATA_DIR={raw}\n",
        encoding="utf-8",
    )
    assert Settings(_env_file=env).browser_user_data_dir is None


def test_user_data_dir_defaults_to_unset(monkeypatch):
    from app.config.settings import Settings

    monkeypatch.delenv("BROWSER_USER_DATA_DIR", raising=False)
    assert Settings(database_url="x", _env_file=None).browser_user_data_dir is None


@pytest.mark.asyncio
@pytest.mark.parametrize("headless", [True, False])
async def test_browser_headless_setting_is_forwarded_to_playwright(
    settings, headless, monkeypatch
):
    """BROWSER_HEADLESS must actually reach `chromium.launch()`.

    Nothing asserted this before, so a headed-mode regression would have been
    invisible until someone looked for a window that never appeared.
    """
    from app.services.browser import BrowserSession

    settings.browser_headless = headless
    captured: dict = {}
    monkeypatch.setattr("playwright.async_api.async_playwright", _fake_playwright(captured))

    session = BrowserSession("t", settings)
    try:
        await session.start()
        assert captured["launch"]["headless"] is headless
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_browser_viewport_and_timeout_are_forwarded(settings, monkeypatch):
    from app.services.browser import BrowserSession

    settings.browser_viewport_width = 1024
    settings.browser_viewport_height = 640
    settings.browser_timeout_ms = 12_345
    captured: dict = {}
    monkeypatch.setattr("playwright.async_api.async_playwright", _fake_playwright(captured))

    session = BrowserSession("t", settings)
    try:
        await session.start()
        assert captured["context"]["viewport"] == {"width": 1024, "height": 640}
        assert captured["timeout_ms"] == 12_345
    finally:
        await session.close()


def test_headless_defaults_to_true_when_unset(monkeypatch):
    """Absent configuration must preserve the existing headless behaviour.

    `_env_file=None` is essential: without it this reads the developer's local
    `.env`, so the assertion would track whatever they last set rather than the
    shipped default.
    """
    from app.config.settings import Settings

    monkeypatch.delenv("BROWSER_HEADLESS", raising=False)
    assert Settings(database_url="x", _env_file=None).browser_headless is True


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("false", False), ("False", False), ("0", False), ("no", False),
     ("true", True), ("True", True), ("1", True), ("yes", True)],
)
def test_headless_env_value_parses(tmp_path, raw, expected):
    """`BROWSER_HEADLESS=false` in .env must parse to a real boolean."""
    from app.config.settings import Settings

    env = tmp_path / ".env"
    env.write_text(
        f"DATABASE_URL=postgresql+asyncpg://u:p@h:5432/d\nBROWSER_HEADLESS={raw}\n",
        encoding="utf-8",
    )
    assert Settings(_env_file=env).browser_headless is expected


# ------------------------------------------------- browser launch failures


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raised", "expect_type", "expect_text"),
    [
        (
            RuntimeError("Executable doesn't exist at C:\\...\\chrome.exe"),
            "RuntimeError",
            "Executable doesn't exist",
        ),
        # The symptom actually observed: a bare NotImplementedError stringifies
        # to "", producing "could not launch the browser: ." in the trace.
        (NotImplementedError(), "NotImplementedError", "(no message)"),
        (OSError(), "OSError", "(no message)"),
    ],
)
async def test_launch_failure_preserves_the_original_exception(
    settings, raised, expect_type, expect_text, monkeypatch
):
    """The original Playwright exception must survive cleanup.

    Regression: `start()` called `await self.close()` before formatting the
    error, and used only `str(exc)`. Exceptions with no message rendered as an
    empty string, so the trace said "could not launch the browser: ." and the
    agent invented a cause for a failure it could not see.
    """
    from app.services.browser import BrowserError, BrowserSession

    session = BrowserSession("t", settings)
    closed: list[bool] = []

    class FakeChromium:
        async def launch(self, **kwargs):
            raise raised

    class FakePlaywright:
        chromium = FakeChromium()

        async def stop(self):
            closed.append(True)

    class FakeStarter:
        async def start(self):
            return FakePlaywright()

    monkeypatch.setattr(
        "playwright.async_api.async_playwright", lambda: FakeStarter()
    )

    with pytest.raises(BrowserError) as excinfo:
        await session.start()

    message = str(excinfo.value)
    assert expect_type in message, f"exception type lost from: {message!r}"
    assert expect_text in message, f"detail lost from: {message!r}"

    # The empty-detail bug must not recur in any form.
    assert "browser: ." not in message
    assert "browser: . " not in message

    # Cleanup still ran, and the original exception is chained for the trace.
    assert closed, "close() was not called after a failed launch"
    assert excinfo.value.__cause__ is raised


@pytest.mark.asyncio
async def test_launch_failure_leaves_the_session_closed(settings, monkeypatch):
    """A failed launch must not leave a half-open session cached."""
    from app.services.browser import BrowserError, BrowserSession

    class FakeChromium:
        async def launch(self, **kwargs):
            raise RuntimeError("boom")

    class FakePlaywright:
        chromium = FakeChromium()

        async def stop(self):
            return None

    class FakeStarter:
        async def start(self):
            return FakePlaywright()

    monkeypatch.setattr(
        "playwright.async_api.async_playwright", lambda: FakeStarter()
    )

    session = BrowserSession("t", settings)
    with pytest.raises(BrowserError):
        await session.start()

    assert session.is_open is False
    # `current_url` became the coroutine `get_url()` so it is only ever read on
    # the browser loop. The intent is unchanged: no page, no URL.
    assert await session.get_url() == ""


@pytest.mark.asyncio
async def test_preserved_launch_error_reaches_the_dependency_classifier(settings, monkeypatch):
    """End to end: a missing binary must now be classified, not swallowed.

    Previously the detail was lost before `translate()` saw it, so the
    DEPENDENCY_MISSING markers could never match.
    """
    from app.services.browser import BrowserError, BrowserSession
    from app.tools.browser import _BrowserTool

    class FakeChromium:
        async def launch(self, **kwargs):
            raise RuntimeError(
                "BrowserType.launch: Executable doesn't exist at "
                "C:\\ms-playwright\\chromium_headless_shell-1234\\x.exe"
            )

    class FakePlaywright:
        chromium = FakeChromium()

        async def stop(self):
            return None

    class FakeStarter:
        async def start(self):
            return FakePlaywright()

    monkeypatch.setattr(
        "playwright.async_api.async_playwright", lambda: FakeStarter()
    )

    session = BrowserSession("t", settings)
    with pytest.raises(BrowserError) as excinfo:
        await session.start()

    failure = _BrowserTool.translate(excinfo.value)
    assert failure.error.code is ToolErrorCode.DEPENDENCY_MISSING
    assert failure.error.retryable is False


# ---------------------------------------------------------------- browser


#: The exact text produced when the pinned Chromium revision is not downloaded.
MISSING_BINARY_ERROR = (
    "could not launch the browser: BrowserType.launch: Executable doesn't exist at "
    r"C:\Users\x\AppData\Local\ms-playwright\chromium_headless_shell-1234"
    "\\chrome-headless-shell-win64\\chrome-headless-shell.exe\n"
    "╔════════════════════════════════════════════════════════════╗\n"
    "║ Looks like Playwright was just installed or updated.       ║\n"
    "║ Please run the following command to download new browsers: ║\n"
    "║     playwright install                                     ║\n"
    "╚════════════════════════════════════════════════════════════╝. "
    "If this is a fresh install, run `playwright install chromium`."
)


def test_missing_browser_binary_is_dependency_missing_not_execution_error():
    """Regression: a missing Chromium binary was classified EXECUTION_ERROR.

    The agent was then told to "call browser_observe" - to observe a browser
    that could not start - instead of being told the capability is unavailable.
    """
    from app.services.browser import BrowserError
    from app.tools.browser import _BrowserTool

    failure = _BrowserTool.translate(BrowserError(MISSING_BINARY_ERROR))

    assert failure.error.code is ToolErrorCode.DEPENDENCY_MISSING
    assert failure.error.retryable is False

    hint = failure.error.recovery_hint
    assert "not installed" in hint
    assert "Do not retry" in hint
    # The old advice must not survive for this failure mode.
    assert "browser_observe" not in hint


def test_missing_playwright_package_still_dependency_missing():
    """The import-failure path must keep its existing classification."""
    from app.services.browser import BrowserError
    from app.tools.browser import _BrowserTool

    failure = _BrowserTool.translate(
        BrowserError(
            "playwright is not installed. Run: pip install playwright && "
            "playwright install chromium"
        )
    )
    assert failure.error.code is ToolErrorCode.DEPENDENCY_MISSING
    assert failure.error.retryable is False


@pytest.mark.parametrize(
    ("message", "expected_code", "expected_retryable"),
    [
        ("navigation to https://x.com failed: Timeout 30000ms exceeded", ToolErrorCode.TIMEOUT, True),
        ("element [3] is no longer on the page. Call browser_observe again.", ToolErrorCode.NOT_FOUND, False),
        ("no browser page is open. Call open_browser first.", ToolErrorCode.NOT_FOUND, False),
        ("scheme 'file' is not permitted (only http/https)", ToolErrorCode.UNSAFE_INPUT, False),
        ("host 'metadata.google.internal' is blocked", ToolErrorCode.UNSAFE_INPUT, False),
        ("host 'x' resolves to private address 10.0.0.1; refused", ToolErrorCode.UNSAFE_INPUT, False),
        ("could not click element [2]: intercepted by an overlay", ToolErrorCode.EXECUTION_ERROR, False),
    ],
)
def test_other_browser_errors_keep_their_classification(
    message, expected_code, expected_retryable
):
    """The dependency branch must not swallow unrelated failures."""
    from app.services.browser import BrowserError
    from app.tools.browser import _BrowserTool

    failure = _BrowserTool.translate(BrowserError(message))
    assert failure.error.code is expected_code
    assert failure.error.retryable is expected_retryable


@pytest.mark.parametrize(
    "message",
    [
        "host 'internal' is on the configured blocklist",
        "address '10.0.0.5' is in private/reserved space",
        "host 'x' is not on the configured allowlist (example.com)",
    ],
)
def test_known_gap_some_net_guard_refusals_are_not_flagged_unsafe(message):
    """Documents current behaviour, NOT desired behaviour.

    `translate()` matches the substring "blocked", but net_guard says
    "blocklist", "private/reserved space" and "allowlist" - none of which
    contain it. These security refusals therefore surface as generic
    EXECUTION_ERROR.

    Out of scope for the dependency-classification fix, so left unchanged and
    recorded here. If someone widens the matching, this test will fail and
    should simply be deleted.
    """
    from app.services.browser import BrowserError
    from app.tools.browser import _BrowserTool

    failure = _BrowserTool.translate(BrowserError(message))
    assert failure.error.code is ToolErrorCode.EXECUTION_ERROR
    # The refusal is still surfaced verbatim, so the agent is not misled about
    # what happened - only about how the failure is categorised.
    assert failure.error.retryable is False


def test_dependency_check_wins_over_a_coincidental_timeout_mention():
    """A launch failure naming a timeout must still be fatal, not retried."""
    from app.services.browser import BrowserError
    from app.tools.browser import _BrowserTool

    failure = _BrowserTool.translate(
        BrowserError(
            "could not launch the browser: Executable doesn't exist at ... "
            "(timeout 30000ms while starting)"
        )
    )
    assert failure.error.code is ToolErrorCode.DEPENDENCY_MISSING
    assert failure.error.retryable is False


def test_each_failure_kind_gets_its_own_hint():
    """Regression: one generic hint was attached to every browser error."""
    from app.tools.browser import _RECOVERY_HINTS

    hints = list(_RECOVERY_HINTS.values())
    assert len(set(hints)) == len(hints), "recovery hints are not distinct"
    assert all(hint.strip() for hint in hints)


# ---------------------------------------------------------------- sandbox


@pytest.mark.parametrize(
    "source",
    [
        "import os",
        "import subprocess",
        "import socket",
        "import pathlib",
        "__import__('os')",
        "eval('1+1')",
        "exec('x=1')",
        "().__class__.__bases__[0].__subclasses__()",
        "x = (1).__class__",
        "from os import path",
        "import requests",
    ],
)
def test_sandbox_rejects_unsafe_source(source):
    with pytest.raises(StaticCheckError):
        check_source(source)


@pytest.mark.parametrize(
    "source",
    [
        "result = 1 + 1",
        "import pandas as pd\nimport numpy as np\nresult = int(np.array([1,2]).sum())",
        "import json, re, math, statistics\nresult = math.pi",
        "from collections import Counter\nresult = dict(Counter('aab'))",
    ],
)
def test_sandbox_allows_data_work(source):
    check_source(source)  # must not raise


@pytest.mark.asyncio
async def test_python_tool_returns_result_and_stdout(registry, tool_context):
    result = await registry.require("python_analysis").run(
        tool_context,
        {"code": "print('hello')\nresult = {'total': sum(range(5))}", "purpose": "t"},
    )
    assert result.ok
    assert result.output["result"] == {"total": 10}
    assert "hello" in result.output["stdout"]


@pytest.mark.asyncio
async def test_python_tool_reports_tracebacks_without_crashing(registry, tool_context):
    result = await registry.require("python_analysis").run(
        tool_context, {"code": "result = 1 / 0"}
    )
    assert not result.ok
    assert result.error.code is ToolErrorCode.EXECUTION_ERROR
    assert "ZeroDivisionError" in result.error.detail["traceback"]


@pytest.mark.asyncio
async def test_python_tool_cannot_write_outside_the_workspace(registry, tool_context):
    result = await registry.require("python_analysis").run(
        tool_context,
        {"code": "with open('C:/Windows/Temp/agentos_escape.txt','w') as f: f.write('x')"},
    )
    assert not result.ok, "sandbox allowed a write outside the workspace"


@pytest.mark.asyncio
async def test_python_tool_registers_files_it_writes_as_artifacts(
    registry, tool_context, workspace
):
    result = await registry.require("python_analysis").run(
        tool_context,
        {"code": "with open('generated.txt','w') as f: f.write('data')\nresult='ok'"},
    )
    assert result.ok
    assert workspace.exists("generated.txt")
    assert any(a.relative_path == "generated.txt" for a in result.artifacts)


# ------------------------------------------------------------------ email


@pytest.mark.asyncio
async def test_draft_email_writes_a_draft_and_validates_addresses(
    registry, tool_context, workspace
):
    ok = await registry.require("draft_email").run(
        tool_context, {"to": ["a@b.com"], "subject": "S", "body": "hello"}
    )
    assert ok.ok
    assert workspace.exists(ok.output["path"])

    bad = await registry.require("draft_email").run(
        tool_context, {"to": ["nope"], "subject": "S", "body": "hello"}
    )
    assert not bad.ok
    assert bad.error.code is ToolErrorCode.INVALID_ARGUMENTS


@pytest.mark.asyncio
async def test_send_email_dry_run_does_not_send(registry, tool_context, workspace):
    result = await registry.require("send_email").run(
        tool_context, {"to": ["a@b.com"], "subject": "S", "body": "hello"}
    )
    assert result.ok
    assert result.output["sent"] is False
    assert result.output["dry_run"] is True
    assert workspace.exists(result.output["path"])
    assert "DRY RUN" in result.summary


@pytest.mark.asyncio
async def test_send_email_without_smtp_config_fails_clearly(registry, tool_context, settings):
    settings.email_dry_run = False
    settings.smtp_host = None
    result = await registry.require("send_email").run(
        tool_context, {"to": ["a@b.com"], "subject": "S", "body": "hello"}
    )
    assert not result.ok
    assert result.error.code is ToolErrorCode.DEPENDENCY_MISSING


# ------------------------------------------------------------- observation


@pytest.mark.asyncio
async def test_error_observation_is_actionable_for_the_model(registry, tool_context):
    result = await registry.require("read_file").run(tool_context, {"path": "nope.txt"})
    text = result.observation_text()
    assert text.startswith("ERROR [")
    assert "unsafe_input" in text or "not found" in text.lower()

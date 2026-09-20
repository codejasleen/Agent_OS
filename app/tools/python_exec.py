"""Controlled Python execution.

The agent needs real computation - parsing scraped numbers, deduplicating
records, aggregating a CSV - and asking an LLM to do arithmetic in its head is
strictly worse than letting it write five lines of pandas. What it must *not*
have is unrestricted access to the host.

Defence layers, in the order they apply:

1. **AST allowlist** - the submitted source is parsed before it runs. Imports
   outside the allowlist, `eval`/`exec`/`__import__`, and dunder attribute
   access (`__class__`, `__globals__`, `__subclasses__` - the standard sandbox
   escape chain) are rejected without executing anything.
2. **Separate process** - never `exec()` in the API process. A crash, an
   infinite loop, or a memory blow-up takes down the child only.
3. **Runtime guards inside the child** - sockets raise, `os.system`/`popen` and
   `subprocess` raise, and `open()` is replaced with a version that refuses
   paths outside the task workspace.
4. **Resource limits** - wall-clock timeout enforced by the parent (all
   platforms); address-space and CPU limits via `resource` (POSIX only).

Honest limitation: this is a hardening layer, not a security boundary against a
determined adversary who controls the prompt. On POSIX the memory cap holds; on
Windows `resource` is unavailable and only the wall-clock timeout applies. For
untrusted multi-tenant input, run the child in a container or gVisor - the
process boundary here is deliberately the seam where that swap happens.
"""

from __future__ import annotations

import ast
import asyncio
import json
import os
import sys
import textwrap
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.tools.base import (
    ArtifactRef,
    Permission,
    RiskLevel,
    Tool,
    ToolContext,
    ToolErrorCode,
    ToolFailure,
    ToolResult,
)

#: Modules user code may import. Chosen for data work, not generality.
ALLOWED_IMPORTS = frozenset(
    {
        "base64", "bisect", "calendar", "cmath", "collections", "copy", "csv",
        "dataclasses", "datetime", "decimal", "difflib", "enum", "fractions",
        "functools", "hashlib", "heapq", "io", "itertools", "json", "math",
        "numbers", "operator", "pprint", "random", "re", "statistics", "string",
        "textwrap", "time", "typing", "unicodedata", "uuid", "zoneinfo",
        # Third-party data stack
        "numpy", "pandas",
    }
)

#: Never importable from user code, even though libraries may use them.
BLOCKED_IMPORTS = frozenset(
    {
        "os", "sys", "subprocess", "socket", "shutil", "ctypes", "importlib",
        "multiprocessing", "threading", "asyncio", "pickle", "marshal", "shelve",
        "http", "urllib", "requests", "httpx", "ftplib", "smtplib", "telnetlib",
        "pty", "signal", "resource", "gc", "inspect", "builtins", "__builtin__",
        "pathlib", "glob", "tempfile", "webbrowser", "platform", "sysconfig",
    }
)

BLOCKED_NAMES = frozenset({"eval", "exec", "compile", "__import__", "globals", "locals",
                           "vars", "breakpoint", "input", "memoryview"})

BLOCKED_ATTRIBUTES = frozenset(
    {
        "__class__", "__bases__", "__subclasses__", "__globals__", "__code__",
        "__closure__", "__mro__", "__dict__", "__builtins__", "__loader__",
        "__getattribute__", "__reduce__", "__reduce_ex__",
    }
)


class StaticCheckError(Exception):
    """Raised when submitted code violates the allowlist."""


def check_source(source: str) -> None:
    """Reject unsafe constructs before anything executes."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise StaticCheckError(f"syntax error on line {exc.lineno}: {exc.msg}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_module(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                raise StaticCheckError("relative imports are not permitted")
            _check_module(node.module or "")
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            raise StaticCheckError(f"use of '{node.id}' is not permitted")
        elif isinstance(node, ast.Attribute) and node.attr in BLOCKED_ATTRIBUTES:
            raise StaticCheckError(
                f"attribute access '{node.attr}' is not permitted "
                "(introspection is blocked)"
            )


def _check_module(dotted: str) -> None:
    root = dotted.split(".")[0]
    if not root:
        raise StaticCheckError("could not determine module name in import")
    if root in BLOCKED_IMPORTS:
        raise StaticCheckError(
            f"import of '{root}' is blocked. Allowed: {', '.join(sorted(ALLOWED_IMPORTS))}"
        )
    if root not in ALLOWED_IMPORTS:
        raise StaticCheckError(
            f"import of '{root}' is not on the allowlist. "
            f"Allowed: {', '.join(sorted(ALLOWED_IMPORTS))}"
        )


# --------------------------------------------------------------- the child

RUNNER_TEMPLATE = '''\
"""AgentOS sandboxed execution child. Not intended to be run directly."""
import builtins, io, json, sys, traceback
from contextlib import redirect_stderr, redirect_stdout

CODE_PATH = sys.argv[1]
OUT_PATH = sys.argv[2]
WORKDIR = sys.argv[3]
MEMORY_MB = int(sys.argv[4])

# --- resource limits (POSIX only; Windows has no `resource` module) --------
try:
    import resource
    limit = MEMORY_MB * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass

# --- network is off --------------------------------------------------------
def _no_network(*args, **kwargs):
    raise PermissionError(
        "network access is disabled in the code sandbox; "
        "use web_search or browse_webpage instead"
    )

try:
    import socket
    socket.socket = _no_network
    socket.create_connection = _no_network
    socket.socketpair = _no_network
except Exception:
    pass

# --- shelling out is off ---------------------------------------------------
try:
    import os as _os
    _os.system = _no_network
    _os.popen = _no_network
    _os.execv = _no_network
    _os.fork = _no_network
    _os.spawnv = _no_network
except Exception:
    pass
try:
    import subprocess as _sp
    _sp.Popen = _no_network
    _sp.run = _no_network
    _sp.call = _no_network
    _sp.check_output = _no_network
except Exception:
    pass

# --- file access is confined to the workspace ------------------------------
import os.path as _p
_ROOT = _p.realpath(WORKDIR)
_real_open = builtins.open

def _guarded_open(file, mode="r", *args, **kwargs):
    try:
        target = _p.realpath(file if _p.isabs(str(file)) else _p.join(_ROOT, str(file)))
    except Exception:
        raise PermissionError("invalid path")
    if target != _ROOT and not target.startswith(_ROOT + _p.sep):
        raise PermissionError(
            "file access outside the task workspace is not permitted: %s" % file
        )
    return _real_open(target, mode, *args, **kwargs)

builtins.open = _guarded_open

# --- run -------------------------------------------------------------------
with _real_open(CODE_PATH, "r", encoding="utf-8") as handle:
    source = handle.read()

stdout_buffer, stderr_buffer = io.StringIO(), io.StringIO()
namespace = {"__name__": "__agentos__", "__builtins__": builtins}
payload = {"ok": True, "error": None, "traceback": None, "result": None}

try:
    with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
        exec(compile(source, "<agent_code>", "exec"), namespace)
except BaseException as exc:
    payload["ok"] = False
    payload["error"] = "%s: %s" % (type(exc).__name__, exc)
    payload["traceback"] = traceback.format_exc(limit=6)

payload["stdout"] = stdout_buffer.getvalue()
payload["stderr"] = stderr_buffer.getvalue()

# `result` is the documented way to return structured data to the agent.
if "result" in namespace:
    try:
        payload["result"] = json.loads(json.dumps(namespace["result"], default=str))
    except Exception:
        payload["result"] = repr(namespace["result"])

# Report the names the script defined, so the agent can see what it built.
payload["defined"] = sorted(
    k for k, v in namespace.items()
    if not k.startswith("_") and not callable(v) and k != "result"
)[:40]

with _real_open(OUT_PATH, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, default=str)
'''


class PythonAnalysisTool(Tool):
    name = "python_analysis"
    category = "computation"
    description = textwrap.dedent(
        """
        Run Python for calculation, data transformation, CSV/JSON processing and
        analysis. The code runs in a restricted sandbox in the task workspace.

        Conventions:
          * Assign your answer to a variable named `result` - it is returned to
            you as structured data. Anything you `print` is also returned.
          * Files in the workspace are readable by relative path
            (e.g. `open('data.csv')`, `pandas.read_csv('data.csv')`).
          * Files you write land in the workspace and become task artifacts.

        Available imports: pandas, numpy, json, csv, re, math, statistics,
        datetime, collections, itertools, functools and other standard data
        modules. Network access, `os`, `subprocess`, `pathlib` and filesystem
        access outside the workspace are blocked - use the web and file tools
        for those.
        """
    ).strip()
    permission = Permission.AUTO
    risk = RiskLevel.MEDIUM
    side_effect = False
    idempotent = True
    max_attempts = 1  # re-running identical failing code is pure waste
    observation_limit = 10_000
    # Parent-side wall clock. The child gets `PYTHON_TIMEOUT_S`; this outer
    # bound only catches the case where the child never starts at all.
    timeout_s = 180.0

    class Input(BaseModel):
        code: str = Field(description="Python source to execute.")
        purpose: str = Field(
            default="", description="One line on what this computation is for."
        )

    class Output(BaseModel):
        stdout: str
        result: Any = None
        defined: list[str] = Field(default_factory=list)
        files_written: list[str] = Field(default_factory=list)

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        try:
            check_source(args.code)
        except StaticCheckError as exc:
            raise ToolFailure(
                f"code rejected by the sandbox: {exc}",
                code=ToolErrorCode.UNSAFE_INPUT,
                retryable=False,
                recovery_hint=(
                    "Rewrite using only allowed imports and no introspection. "
                    "For web access use web_search/browse_webpage; for files use "
                    "relative paths inside the workspace."
                ),
            ) from exc

        settings = ctx.settings
        scratch = ctx.workspace.resolve(".agentos_exec")
        scratch.mkdir(parents=True, exist_ok=True)

        run_id = uuid.uuid4().hex[:12]
        code_path = scratch / f"code_{run_id}.py"
        out_path = scratch / f"out_{run_id}.json"
        runner_path = scratch / f"runner_{run_id}.py"

        code_path.write_text(args.code, encoding="utf-8")
        runner_path.write_text(RUNNER_TEMPLATE, encoding="utf-8")

        before = {entry["path"] for entry in ctx.workspace.list_files()}

        payload = await self._run_child(
            runner_path, code_path, out_path, ctx.workspace.root, settings
        )

        after = {entry["path"] for entry in ctx.workspace.list_files()}
        new_files = sorted(
            path for path in after - before if not path.startswith(".agentos_exec/")
        )

        for temp in (code_path, out_path, runner_path):
            temp.unlink(missing_ok=True)

        stdout = _clip(payload.get("stdout", ""), settings.python_max_output_chars)
        stderr = _clip(payload.get("stderr", ""), 4000)

        if not payload.get("ok", False):
            raise ToolFailure(
                f"code raised {payload.get('error')}",
                code=ToolErrorCode.EXECUTION_ERROR,
                retryable=False,
                detail={
                    "traceback": payload.get("traceback"),
                    "stdout": stdout,
                    "stderr": stderr,
                },
                recovery_hint="Read the traceback, fix the code, and call the tool again.",
            )

        artifacts = [
            ArtifactRef(
                kind="file",
                name=path.rsplit("/", 1)[-1],
                relative_path=path,
                description=f"Produced by python_analysis: {args.purpose}".strip(": "),
            )
            for path in new_files
        ]

        summary_bits = []
        if payload.get("result") is not None:
            summary_bits.append("returned `result`")
        if stdout.strip():
            summary_bits.append(f"{len(stdout.splitlines())} lines of output")
        if new_files:
            summary_bits.append(f"wrote {len(new_files)} file(s)")

        return ToolResult(
            status="ok",
            summary="Code executed: " + (", ".join(summary_bits) or "no output"),
            output=self.Output(
                stdout=stdout,
                result=payload.get("result"),
                defined=payload.get("defined", []),
                files_written=new_files,
            ).model_dump(),
            artifacts=artifacts,
            metadata={"stderr": stderr} if stderr.strip() else {},
        )

    async def _run_child(
        self, runner: Path, code: Path, out: Path, workdir: Path, settings: Any
    ) -> dict[str, Any]:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",  # isolated: ignore PYTHON* env vars and the user site dir
            str(runner),
            str(code),
            str(out),
            str(workdir),
            str(settings.python_memory_mb),
            cwd=str(workdir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=_child_env(workdir),
        )

        try:
            _, child_stderr = await asyncio.wait_for(
                process.communicate(), timeout=settings.python_timeout_s
            )
        except TimeoutError as exc:
            process.kill()
            await process.wait()
            raise ToolFailure(
                f"code exceeded the {settings.python_timeout_s:.0f}s time limit "
                "and was terminated",
                code=ToolErrorCode.TIMEOUT,
                retryable=False,
                recovery_hint="Simplify the computation or process less data at once.",
            ) from exc

        if not out.exists():
            detail = child_stderr.decode("utf-8", errors="replace")[:2000]
            raise ToolFailure(
                "the sandbox process exited without producing a result "
                f"(exit code {process.returncode})",
                code=ToolErrorCode.EXECUTION_ERROR,
                retryable=False,
                detail={"stderr": detail},
            )

        try:
            return json.loads(out.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ToolFailure(
                f"sandbox produced unreadable output: {exc}",
                code=ToolErrorCode.EXECUTION_ERROR,
                retryable=False,
            ) from exc


def _child_env(workdir: Path) -> dict[str, str]:
    """A scrubbed environment for the sandbox child.

    The point is that no API key ever reaches executed code. We keep only the
    variables the interpreter genuinely needs to start - on Windows that
    includes PATH and SystemRoot for DLL resolution, so a blanket empty env
    would simply fail to launch.
    """
    keep = (
        "PATH", "SYSTEMROOT", "SystemRoot", "COMSPEC", "PATHEXT",
        "TEMP", "TMP", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "LANG", "LC_ALL",
    )
    env = {key: os.environ[key] for key in keep if key in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HOME"] = str(workdir)
    env["USERPROFILE"] = str(workdir)
    return env


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text)} chars total]"


PYTHON_TOOLS: list[Tool] = [PythonAnalysisTool()]

"""Per-task filesystem sandbox.

Every file the agent reads or writes goes through a `Workspace`, which pins all
paths under `WORKSPACE_ROOT/<task_id>/`. This is the enforcement point for
"the agent cannot touch the rest of the disk" - the file tools have no other way
to name a path, and traversal attempts (`../`, absolute paths, symlinks that
escape) raise rather than silently resolving outside the root.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

MAX_FILE_BYTES = 25 * 1024 * 1024


class WorkspaceError(Exception):
    """Raised when a path would escape the workspace or violates a limit."""


class Workspace:
    def __init__(self, root: Path, task_id: uuid.UUID | str) -> None:
        self.task_id = str(task_id)
        self.root = (Path(root) / self.task_id).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def resolve(self, relative_path: str, *, must_exist: bool = False) -> Path:
        """Map a user/agent-supplied path onto a real path inside the workspace."""
        if not relative_path or not str(relative_path).strip():
            raise WorkspaceError("path must not be empty")

        candidate = Path(str(relative_path).strip().replace("\\", "/"))
        if candidate.is_absolute() or (len(candidate.parts) and candidate.parts[0] == ".."):
            raise WorkspaceError(
                f"path must be relative to the workspace, got {relative_path!r}"
            )

        target = (self.root / candidate).resolve()
        # `is_relative_to` on the *resolved* path also defeats symlink escapes.
        if target != self.root and self.root not in target.parents:
            raise WorkspaceError(
                f"path {relative_path!r} escapes the task workspace and was refused"
            )
        if must_exist and not target.exists():
            raise WorkspaceError(f"file not found: {relative_path}")
        return target

    def relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    # ------------------------------------------------------------------
    def write_text(self, relative_path: str, content: str, *, overwrite: bool = True) -> Path:
        data = content.encode("utf-8")
        return self.write_bytes(relative_path, data, overwrite=overwrite)

    def write_bytes(self, relative_path: str, data: bytes, *, overwrite: bool = True) -> Path:
        if len(data) > MAX_FILE_BYTES:
            raise WorkspaceError(
                f"refusing to write {len(data)} bytes (limit {MAX_FILE_BYTES})"
            )
        target = self.resolve(relative_path)
        if target.exists() and not overwrite:
            raise WorkspaceError(f"file already exists: {relative_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target

    def append_text(self, relative_path: str, content: str) -> Path:
        target = self.resolve(relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(content)
        return target

    def read_text(self, relative_path: str, *, max_chars: int | None = None) -> str:
        target = self.resolve(relative_path, must_exist=True)
        if target.stat().st_size > MAX_FILE_BYTES:
            raise WorkspaceError(f"file too large to read: {relative_path}")
        text = target.read_text(encoding="utf-8", errors="replace")
        if max_chars is not None and len(text) > max_chars:
            return text[:max_chars] + f"\n... [truncated, {len(text)} chars total]"
        return text

    def read_bytes(self, relative_path: str) -> bytes:
        return self.resolve(relative_path, must_exist=True).read_bytes()

    def exists(self, relative_path: str) -> bool:
        try:
            return self.resolve(relative_path).exists()
        except WorkspaceError:
            return False

    def list_files(self, subdirectory: str = ".") -> list[dict[str, object]]:
        base = self.resolve(subdirectory) if subdirectory not in (".", "") else self.root
        if not base.exists():
            return []
        entries: list[dict[str, object]] = []
        for path in sorted(base.rglob("*")):
            if path.is_file():
                stat = path.stat()
                entries.append(
                    {
                        "path": self.relative(path),
                        "size_bytes": stat.st_size,
                        "modified_at": stat.st_mtime,
                    }
                )
        return entries

    def destroy(self) -> None:
        """Remove the whole workspace. Used by tests and retention cleanup."""
        shutil.rmtree(self.root, ignore_errors=True)

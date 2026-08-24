"""Filesystem confinement for a single target repository.

Every git/GitHub action resolves through a Sandbox instance. The LLM never
supplies an absolute path or a working directory: it only names paths relative
to the sandbox, and this module decides whether they are legal.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from core.exceptions import SandboxError
from core.logger import getLogger

logger = getLogger("sandbox")

# Paths the agent may never read or mutate, even inside the project root.
BLOCKED_SEGMENTS = {".git/config", ".git/hooks"}


@dataclass(frozen=True)
class Sandbox:
    """An immutable handle to the one directory gitChat is allowed to touch."""

    projectRoot: Path

    @classmethod
    def create(cls, path: Path | str) -> "Sandbox":
        candidate = Path(path).expanduser()
        try:
            resolved = candidate.resolve(strict=True)
        except (OSError, FileNotFoundError) as exc:
            raise SandboxError(
                f"Project path does not exist: {candidate}",
                code="E_PATH_MISSING",
                details=str(exc),
            ) from exc

        if not resolved.is_dir():
            raise SandboxError(f"Project path is not a directory: {resolved}", code="E_NOT_A_DIR")

        logger.info("Sandbox created at %s (git repo: %s)", resolved, (resolved / ".git").exists())
        return cls(projectRoot=resolved)

    @property
    def isGitRepo(self) -> bool:
        return (self.projectRoot / ".git").exists()

    @property
    def name(self) -> str:
        return self.projectRoot.name

    @property
    def slug(self) -> str:
        """Stable, filesystem-safe id used to namespace memory and sessions.

        Includes a path hash so two projects with the same folder name never
        share a memory store.
        """
        digest = hashlib.sha256(str(self.projectRoot).encode("utf-8")).hexdigest()[:8]
        safeName = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.name)
        return f"{safeName}-{digest}"

    def resolvePath(self, relativePath: str) -> Path:
        """Resolve a caller-supplied relative path, refusing sandbox escapes."""
        cleaned = (relativePath or ".").strip().replace("\\", "/")

        if Path(cleaned).is_absolute() or (len(cleaned) > 1 and cleaned[1] == ":"):
            raise SandboxError(
                f"Absolute paths are not allowed: '{relativePath}'",
                code="E_ABSOLUTE_PATH",
                details="Provide a path relative to the project root.",
            )

        candidate = (self.projectRoot / cleaned).resolve()
        if candidate != self.projectRoot and self.projectRoot not in candidate.parents:
            raise SandboxError(
                f"Path '{relativePath}' escapes the project sandbox",
                code="E_PATH_ESCAPE",
                details=f"Sandbox root is {self.projectRoot}",
            )

        relative = candidate.relative_to(self.projectRoot).as_posix()
        if any(relative == blocked or relative.startswith(f"{blocked}/") for blocked in BLOCKED_SEGMENTS):
            raise SandboxError(
                f"Path '{relative}' is protected and cannot be accessed",
                code="E_PROTECTED_PATH",
            )
        return candidate

    def validatePathArgs(self, paths: list[str]) -> list[str]:
        """Validate a batch of paths, returning them normalised for git."""
        validated = []
        for path in paths:
            resolved = self.resolvePath(path)
            if resolved == self.projectRoot:
                validated.append(".")
            else:
                validated.append(resolved.relative_to(self.projectRoot).as_posix())
        return validated

    def describe(self) -> str:
        kind = "git repository" if self.isGitRepo else "plain directory (not yet a git repo)"
        return f"{self.projectRoot} ({kind})"

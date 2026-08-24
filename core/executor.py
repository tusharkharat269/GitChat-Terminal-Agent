"""Subprocess execution, locked to the sandbox.

Commands are always passed as an argument list with shell=False, so no value
produced by the LLM can be interpreted as shell syntax. Interactive prompts are
disabled via the environment, otherwise a credential prompt would hang the
agent forever with no way to answer it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field

from config.settings import getSettings
from core.confirm import ConfirmationGate, Risk
from core.exceptions import CommandError, ConfirmationDenied
from core.logger import getLogger
from core.sandbox import Sandbox

logger = getLogger("executor")

# Prevents git/gh from blocking on pagers, credential prompts, or update checks.
NON_INTERACTIVE_ENV = {
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_PAGER": "cat",
    "GIT_ASKPASS": "echo",
    "GCM_INTERACTIVE": "never",
    "GH_PAGER": "cat",
    "GH_PROMPT_DISABLED": "1",
    "GH_NO_UPDATE_NOTIFIER": "1",
    "NO_COLOR": "1",
    "PYTHONIOENCODING": "utf-8",
}


def truncateOutput(text: str, maxChars: int) -> str:
    """Middle-truncate so both the start and the tail (where errors live) survive."""
    if len(text) <= maxChars:
        return text
    headSize = int(maxChars * 0.6)
    tailSize = maxChars - headSize
    omitted = len(text) - maxChars
    return f"{text[:headSize]}\n\n... [{omitted} characters truncated] ...\n\n{text[-tailSize:]}"


@dataclass
class CommandResult:
    command: str
    exitCode: int
    stdout: str = ""
    stderr: str = ""
    durationMs: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.exitCode == 0

    def render(self, maxChars: int | None = None) -> str:
        """Format the result as the string the LLM will read."""
        limit = maxChars or getSettings().maxOutputChars
        status = "SUCCESS" if self.ok else f"FAILED (exit {self.exitCode})"
        body = (self.stdout or "").strip()
        errors = (self.stderr or "").strip()

        parts = [f"$ {self.command}", f"status: {status}"]
        if body:
            parts.append(f"stdout:\n{truncateOutput(body, limit)}")
        if errors:
            parts.append(f"stderr:\n{truncateOutput(errors, limit // 2)}")
        if not body and not errors:
            parts.append("(no output)")
        return "\n".join(parts)


class CommandExecutor:
    """Runs whitelisted binaries inside one sandbox, behind the confirmation gate."""

    ALLOWED_BINARIES = {"git", "gh"}

    def __init__(self, sandbox: Sandbox, gate: ConfirmationGate | None = None):
        self.sandbox = sandbox
        self.gate = gate or ConfirmationGate()
        self.settings = getSettings()
        self.history: list[CommandResult] = []

    @staticmethod
    def isAvailable(binary: str) -> bool:
        return shutil.which(binary) is not None

    def _buildEnv(self) -> dict[str, str]:
        env = os.environ.copy()
        env.update(NON_INTERACTIVE_ENV)
        if self.settings.githubToken:
            env.setdefault("GH_TOKEN", self.settings.githubToken)
        return env

    def run(self, binary: str, args: list[str], timeout: int | None = None) -> CommandResult:
        """Execute `binary args...` inside the sandbox and never raise on non-zero exit."""
        if binary not in self.ALLOWED_BINARIES:
            raise CommandError(
                f"Binary '{binary}' is not permitted",
                code="E_BINARY_FORBIDDEN",
                details=f"Allowed: {sorted(self.ALLOWED_BINARIES)}",
            )

        args = [str(a) for a in args]
        commandLine = f"{binary} {' '.join(args)}"

        risk: Risk | None = self.gate.check(binary, args)
        if risk is not None:
            raise ConfirmationDenied(
                f"Operation cancelled by user: {risk.reason}",
                details=f"{risk.impact} Command was: {commandLine}",
            )

        if not self.isAvailable(binary):
            raise CommandError(
                f"'{binary}' is not installed or not on PATH",
                code="E_BINARY_MISSING",
                details=f"Install it and re-run. Command was: {commandLine}",
            )

        started = time.perf_counter()
        try:
            completed = subprocess.run(
                [binary, *args],
                cwd=self.sandbox.projectRoot,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout or self.settings.commandTimeout,
                shell=False,
                env=self._buildEnv(),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = int((time.perf_counter() - started) * 1000)
            logger.error("Timeout after %sms: %s", elapsed, commandLine)
            raise CommandError(
                f"Command timed out after {timeout or self.settings.commandTimeout}s",
                code="E_TIMEOUT",
                details=f"Command was: {commandLine}. It may require credentials or network access.",
            ) from exc
        except OSError as exc:
            logger.exception("OS error running: %s", commandLine)
            raise CommandError(
                f"Failed to execute '{commandLine}'", code="E_SPAWN", details=str(exc)
            ) from exc

        result = CommandResult(
            command=commandLine,
            exitCode=completed.returncode,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
            durationMs=int((time.perf_counter() - started) * 1000),
        )
        self.history.append(result)
        logger.info("exit=%s %sms | %s", result.exitCode, result.durationMs, commandLine)
        if not result.ok:
            logger.debug("stderr: %s", result.stderr.strip()[:500])
        return result

    def git(self, args: list[str], timeout: int | None = None) -> CommandResult:
        return self.run("git", args, timeout)

    def gh(self, args: list[str], timeout: int | None = None) -> CommandResult:
        return self.run("gh", args, timeout)

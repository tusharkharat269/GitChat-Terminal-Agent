"""Typed errors carrying stable machine-readable codes.

Codes are surfaced to the LLM so it can reason about *why* something failed
instead of only seeing free-text stderr.
"""

from __future__ import annotations


class GitChatError(Exception):
    """Base class for every recoverable gitChat failure."""

    code = "E_UNKNOWN"

    def __init__(self, message: str, code: str | None = None, details: str = ""):
        super().__init__(message)
        self.message = message
        self.details = details
        if code:
            self.code = code

    def __str__(self) -> str:
        suffix = f" | {self.details}" if self.details else ""
        return f"[{self.code}] {self.message}{suffix}"


class SandboxError(GitChatError):
    """A path or command tried to act outside the active project root."""

    code = "E_SANDBOX"


class CommandError(GitChatError):
    """A subprocess failed, timed out, or the binary was missing."""

    code = "E_COMMAND"


class ConfirmationDenied(GitChatError):
    """The user rejected a destructive operation."""

    code = "E_DENIED"


class ConfigError(GitChatError):
    """Missing or invalid configuration, typically absent API keys."""

    code = "E_CONFIG"


class ProviderError(GitChatError):
    """No usable GitHub backend (neither `gh` CLI nor a REST token)."""

    code = "E_PROVIDER"

"""Ambient runtime context for tool functions.

LangChain tools receive their arguments from the model, so the sandbox and the
executor must arrive out-of-band: the model can pick *what* to do but never
*where*. A ContextVar keeps that binding implicit and un-forgeable.
"""

from __future__ import annotations

from contextvars import ContextVar

from core.exceptions import GitChatError
from core.executor import CommandExecutor

_activeExecutor: ContextVar[CommandExecutor | None] = ContextVar("activeExecutor", default=None)


def bindExecutor(executor: CommandExecutor) -> None:
    _activeExecutor.set(executor)


def getExecutor() -> CommandExecutor:
    executor = _activeExecutor.get()
    if executor is None:
        raise GitChatError(
            "No active project is bound to this session",
            code="E_NO_CONTEXT",
            details="A project must be selected before running git operations.",
        )
    return executor


def getSandbox():
    return getExecutor().sandbox

"""Rotating file logger.

Console output is owned by the Rich UI layer, so this handler stays file-only
to avoid interleaving log lines with the interactive prompt.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from config.settings import getSettings

_configured = False


def setupLogging() -> None:
    global _configured
    if _configured:
        return

    settings = getSettings()
    settings.logsDir.mkdir(parents=True, exist_ok=True)

    handler = RotatingFileHandler(
        settings.logsDir / "gitchat.log",
        maxBytes=2_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s")
    )

    root = logging.getLogger("gitchat")
    root.setLevel(getattr(logging, settings.logLevel.upper(), logging.INFO))
    root.addHandler(handler)
    root.propagate = False

    # Third-party HTTP chatter would otherwise flood the log at DEBUG.
    for noisy in ("httpx", "httpcore", "openai", "anthropic", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def getLogger(name: str) -> logging.Logger:
    setupLogging()
    return logging.getLogger(f"gitchat.{name}")

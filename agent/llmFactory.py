"""Chat model construction with provider switching.

Either provider can drive the agent; if the configured one has no key we fall
back to the other rather than failing at the first user query.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from config.settings import getSettings
from core.exceptions import ConfigError
from core.logger import getLogger

logger = getLogger("agent.llm")

MAX_OUTPUT_TOKENS = 4096


def buildLlm(provider: str | None = None) -> tuple[BaseChatModel, str]:
    """Return an initialised chat model and a label describing it."""
    settings = getSettings()
    available = settings.availableProviders()
    if not available:
        raise ConfigError(
            "No LLM API key configured",
            code="E_NO_API_KEY",
            details="Set OPENAI_API_KEY or ANTHROPIC_API_KEY in your .env file.",
        )

    chosen = (provider or settings.llmProvider).lower()
    if chosen not in available:
        logger.warning("No key for '%s'; falling back to '%s'", chosen, available[0])
        chosen = available[0]

    if chosen == "openai":
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(
            model=settings.openaiModel,
            api_key=settings.openaiApiKey,
            temperature=settings.temperature,
            timeout=120,
            max_retries=2,
        )
        label = f"openai:{settings.openaiModel}"
    else:
        from langchain_anthropic import ChatAnthropic

        model = ChatAnthropic(
            model=settings.anthropicModel,
            api_key=settings.anthropicApiKey,
            temperature=settings.temperature,
            max_tokens=MAX_OUTPUT_TOKENS,
            timeout=120,
            max_retries=2,
        )
        label = f"anthropic:{settings.anthropicModel}"

    logger.info("LLM ready: %s", label)
    return model, label

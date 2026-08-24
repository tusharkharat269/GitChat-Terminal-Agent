"""Single place where the agent's capabilities are assembled.

Adding a new capability means writing one `@tool` function and appending it to
its module list; the graph and prompts pick it up automatically.
"""

from __future__ import annotations

from langchain_core.tools import BaseTool

from core.logger import getLogger
from tools.githubTools import GITHUB_TOOLS
from tools.gitTools import GIT_TOOLS

logger = getLogger("tools.registry")

ALL_TOOLS: list[BaseTool] = [*GIT_TOOLS, *GITHUB_TOOLS]

TOOLS_BY_NAME: dict[str, BaseTool] = {toolItem.name: toolItem for toolItem in ALL_TOOLS}


def getTools() -> list[BaseTool]:
    return ALL_TOOLS


def getTool(name: str) -> BaseTool | None:
    return TOOLS_BY_NAME.get(name)


def describeTools() -> str:
    """Compact capability list injected into the system prompt."""
    return "\n".join(
        f"- {toolItem.name}: {(toolItem.description or '').strip().splitlines()[0]}"
        for toolItem in ALL_TOOLS
    )


logger.info("Registered %d tools", len(ALL_TOOLS))

"""Graph state shared across agent nodes."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    iterations: int
    consecutiveFailures: int
    toolsUsed: Annotated[list[str], operator.add]

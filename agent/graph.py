"""The LangGraph agent: observe -> act -> evaluate -> recover -> answer.

Each user query starts from a fresh message list; continuity comes from the
memory block injected into the system prompt. That keeps token usage flat
across a long session instead of growing without bound.
"""

from __future__ import annotations

from typing import Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from agent.llmFactory import buildLlm
from agent.prompts import FORCED_ANSWER_NOTICE, REPEATED_FAILURE_NOTICE, buildSystemPrompt
from agent.state import AgentState
from config.settings import getSettings
from core.exceptions import GitChatError
from core.logger import getLogger
from core.sandbox import Sandbox
from tools.registry import describeTools, getTool, getTools

logger = getLogger("agent.graph")

MAX_CONSECUTIVE_FAILURES = 3
TOOL_PREVIEW_CHARS = 160

ToolStartHook = Callable[[str, dict], None]
ToolEndHook = Callable[[str, bool, str], None]


class GitChatAgent:
    """Wraps the compiled graph with the per-query plumbing around it."""

    def __init__(
        self,
        sandbox: Sandbox,
        onToolStart: ToolStartHook | None = None,
        onToolEnd: ToolEndHook | None = None,
        provider: str | None = None,
    ):
        self.sandbox = sandbox
        self.settings = getSettings()
        self.onToolStart = onToolStart
        self.onToolEnd = onToolEnd
        self.llm, self.modelLabel = buildLlm(provider)
        self.tools = getTools()
        self.llmWithTools = self.llm.bind_tools(self.tools)
        self.graph = self._buildGraph()

    # ---------------------------------------------------------------- nodes

    def _agentNode(self, state: AgentState) -> dict:
        try:
            response = self.llmWithTools.invoke(state["messages"])
        except Exception as exc:  # surface model/network failures as a normal answer
            logger.exception("LLM invocation failed")
            response = AIMessage(
                content=f"I could not reach the language model ({type(exc).__name__}: {exc}). "
                "Check your API key and network connection, then try again."
            )
        return {"messages": [response], "iterations": state.get("iterations", 0) + 1}

    def _toolNode(self, state: AgentState) -> dict:
        lastMessage = state["messages"][-1]
        messages: list[ToolMessage] = []
        toolsUsed: list[str] = []
        failures = state.get("consecutiveFailures", 0)

        for call in getattr(lastMessage, "tool_calls", []):
            name, args, callId = call["name"], call.get("args", {}), call["id"]
            toolsUsed.append(name)
            if self.onToolStart:
                self.onToolStart(name, args)

            selected = getTool(name)
            if selected is None:
                content = f"ERROR [E_UNKNOWN_TOOL] No tool named '{name}' exists."
            else:
                try:
                    content = str(selected.invoke(args))
                except GitChatError as exc:
                    content = f"ERROR {exc}"
                except Exception as exc:  # bad arguments from the model land here
                    logger.exception("Tool '%s' raised", name)
                    content = (
                        f"ERROR [E_TOOL_EXCEPTION] Tool '{name}' failed: {type(exc).__name__}: {exc}. "
                        "Check the arguments you passed and try a corrected call."
                    )

            failed = content.startswith("ERROR") or "status: FAILED" in content
            failures = failures + 1 if failed else 0
            if self.onToolEnd:
                self.onToolEnd(name, not failed, content[:TOOL_PREVIEW_CHARS])
            messages.append(ToolMessage(content=content, tool_call_id=callId, name=name))

        result: dict = {"messages": messages, "toolsUsed": toolsUsed, "consecutiveFailures": failures}
        if failures >= MAX_CONSECUTIVE_FAILURES:
            logger.warning("%d consecutive tool failures; injecting recovery guidance", failures)
            result["messages"] = [*messages, SystemMessage(content=REPEATED_FAILURE_NOTICE)]
        return result

    def _finalizeNode(self, state: AgentState) -> dict:
        """Answer without tools once the iteration budget is spent."""
        messages = [*state["messages"], SystemMessage(content=FORCED_ANSWER_NOTICE)]
        try:
            response = self.llm.invoke(messages)
        except Exception as exc:
            logger.exception("LLM invocation failed during finalize")
            response = AIMessage(
                content="I ran out of steps for this request and could not summarise the result "
                f"({type(exc).__name__}). The operations already reported above did run."
            )
        return {"messages": [response]}

    # ---------------------------------------------------------------- routing

    def _route(self, state: AgentState) -> str:
        lastMessage = state["messages"][-1]
        if not getattr(lastMessage, "tool_calls", None):
            return "done"
        if state.get("iterations", 0) >= self.settings.maxIterations:
            logger.warning("Iteration limit (%d) reached", self.settings.maxIterations)
            return "finalize"
        return "act"

    def _buildGraph(self):
        builder = StateGraph(AgentState)
        builder.add_node("agent", self._agentNode)
        builder.add_node("tools", self._toolNode)
        builder.add_node("finalize", self._finalizeNode)

        builder.add_edge(START, "agent")
        builder.add_conditional_edges(
            "agent", self._route, {"act": "tools", "finalize": "finalize", "done": END}
        )
        builder.add_edge("tools", "agent")
        builder.add_edge("finalize", END)
        return builder.compile()

    # ---------------------------------------------------------------- public

    def run(self, query: str, memoryContext: str = "") -> dict:
        """Answer one user query. Returns {"answer", "toolsUsed", "iterations"}."""
        systemPrompt = buildSystemPrompt(self.sandbox, describeTools(), memoryContext)
        initialState: AgentState = {
            "messages": [SystemMessage(content=systemPrompt), HumanMessage(content=query)],
            "iterations": 0,
            "consecutiveFailures": 0,
            "toolsUsed": [],
        }

        try:
            finalState = self.graph.invoke(
                initialState,
                config={"recursion_limit": self.settings.maxIterations * 2 + 6},
            )
        except Exception as exc:
            logger.exception("Graph execution failed")
            return {
                "answer": f"The agent hit an unrecoverable error: {type(exc).__name__}: {exc}",
                "toolsUsed": [],
                "iterations": 0,
                "ok": False,
            }

        answer = ""
        for message in reversed(finalState["messages"]):
            if isinstance(message, AIMessage) and message.content:
                answer = message.content if isinstance(message.content, str) else str(message.content)
                break

        return {
            "answer": answer or "I completed the request but produced no summary.",
            "toolsUsed": finalState.get("toolsUsed", []),
            "iterations": finalState.get("iterations", 0),
            "ok": True,
        }

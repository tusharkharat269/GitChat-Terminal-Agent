"""Control-flow tests for the agent graph, driven by a stub model.

Verifies routing, the iteration cap, tool dispatch and error recovery without
calling a real LLM.

    python tests/agentLoopTest.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy")

from langchain_core.messages import AIMessage  # noqa: E402

from agent.graph import GitChatAgent  # noqa: E402
from agent.prompts import FORCED_ANSWER_NOTICE, REPEATED_FAILURE_NOTICE  # noqa: E402
from core.confirm import ConfirmationGate  # noqa: E402
from core.context import bindExecutor  # noqa: E402
from core.executor import CommandExecutor  # noqa: E402
from core.sandbox import Sandbox  # noqa: E402

passed, failed = 0, 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    if condition:
        passed += 1
        print(f"  PASS  {label}")
    else:
        failed += 1
        print(f"  FAIL  {label} {('- ' + detail) if detail else ''}")


def toolCall(name: str, args: dict | None = None, callId: str = "call-1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args or {}, "id": callId, "type": "tool_call"}],
    )


class StubLlm:
    """Replays a scripted list of responses, repeating the last one forever."""

    def __init__(self, responses: list[AIMessage]):
        self.responses = responses
        self.calls = 0
        self.seenMessages: list = []

    def invoke(self, messages, *args, **kwargs):
        self.seenMessages = messages
        template = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        # Rebuild each time: add_messages dedupes by id, and a real model never
        # returns the identical message object twice.
        return AIMessage(content=template.content, tool_calls=list(template.tool_calls))


def buildAgent(scripted: list[AIMessage], finalizer: AIMessage | None = None) -> GitChatAgent:
    repo = Path(__file__).resolve().parent.parent / "projects" / "demo-repo"
    sandbox = Sandbox.create(repo)
    bindExecutor(CommandExecutor(sandbox, ConfirmationGate(lambda summary, command: False)))
    agent = GitChatAgent(sandbox)
    agent.llmWithTools = StubLlm(scripted)
    agent.llm = StubLlm([finalizer or AIMessage(content="Summarised without tools.")])
    return agent


def main() -> int:
    print("\n== straight answer, no tools ==")
    agent = buildAgent([AIMessage(content="You are on branch main.")])
    result = agent.run("what branch am I on?")
    check("returns the answer", result["answer"] == "You are on branch main.", result["answer"])
    check("no tools used", result["toolsUsed"] == [])
    check("one iteration", result["iterations"] == 1)

    print("\n== single tool then answer ==")
    agent = buildAgent([toolCall("gitStatus"), AIMessage(content="Working tree is clean.")])
    result = agent.run("is my tree clean?")
    check("tool was executed", result["toolsUsed"] == ["gitStatus"], str(result["toolsUsed"]))
    check("final answer returned", result["answer"] == "Working tree is clean.")
    check("two iterations", result["iterations"] == 2, str(result["iterations"]))

    print("\n== multi-step chain ==")
    agent = buildAgent(
        [
            toolCall("gitStatus", callId="a"),
            toolCall("gitLog", {"maxCount": 3}, callId="b"),
            AIMessage(content="Three commits, tree clean."),
        ]
    )
    result = agent.run("summarise recent work")
    check("both tools ran in order", result["toolsUsed"] == ["gitStatus", "gitLog"], str(result["toolsUsed"]))

    print("\n== unknown tool is reported, not fatal ==")
    agent = buildAgent([toolCall("gitTeleport"), AIMessage(content="That tool does not exist.")])
    result = agent.run("teleport my repo")
    check("run completes", result["ok"])
    check("unknown tool recorded", result["toolsUsed"] == ["gitTeleport"])

    print("\n== bad arguments recover gracefully ==")
    agent = buildAgent(
        [toolCall("gitCommit", {"wrongArgument": 123}), AIMessage(content="I corrected the call.")]
    )
    result = agent.run("commit please")
    check("survives invalid tool args", result["ok"] and result["answer"] == "I corrected the call.")

    print("\n== iteration cap forces an answer ==")
    agent = buildAgent(
        [toolCall("gitStatus")],  # loops forever without the cap
        finalizer=AIMessage(content="Stopped after hitting the tool limit."),
    )
    result = agent.run("loop forever")
    check(
        "cap respected",
        result["iterations"] <= agent.settings.maxIterations,
        f"iterations={result['iterations']}",
    )
    check("finalize node answered", result["answer"] == "Stopped after hitting the tool limit.")
    check("forced-answer notice was injected", any(
        FORCED_ANSWER_NOTICE in str(getattr(m, "content", "")) for m in agent.llm.seenMessages
    ))

    print("\n== repeated failures inject recovery guidance ==")
    agent = buildAgent(
        [toolCall("gitCheckout", {"ref": "--evil-flag"}), AIMessage(content="I cannot use that ref.")]
    )
    agent.llmWithTools = StubLlm(
        [
            toolCall("gitCheckout", {"ref": "--evil-flag"}, callId="1"),
            toolCall("gitCheckout", {"ref": "--evil-flag"}, callId="2"),
            toolCall("gitCheckout", {"ref": "--evil-flag"}, callId="3"),
            AIMessage(content="That ref is invalid; please give a real branch name."),
        ]
    )
    result = agent.run("checkout --evil-flag")
    check("recovery guidance injected", any(
        REPEATED_FAILURE_NOTICE in str(getattr(m, "content", "")) for m in agent.llmWithTools.seenMessages
    ))
    check("agent still answers", result["answer"].startswith("That ref is invalid"), result["answer"])

    print("\n== model failure is surfaced, not crashed ==")
    class ExplodingLlm:
        seenMessages: list = []

        def invoke(self, messages, *args, **kwargs):
            raise RuntimeError("connection reset")

    agent = buildAgent([AIMessage(content="unused")])
    agent.llmWithTools = ExplodingLlm()
    result = agent.run("anything")
    check("returns a readable error", "could not reach the language model" in result["answer"].lower(),
          result["answer"])

    print(f"\n{'=' * 50}\n  {passed} passed, {failed} failed\n{'=' * 50}\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

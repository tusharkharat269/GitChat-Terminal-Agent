"""gitChat entrypoint: pick a project, then chat your way through git and GitHub.

    python main.py
"""

from __future__ import annotations

import sys

from agent.graph import GitChatAgent
from cli import console as ui
from cli.projectPicker import selectProject
from config.settings import getSettings
from core.confirm import ConfirmationGate
from core.context import bindExecutor
from core.exceptions import ConfigError, GitChatError
from core.executor import CommandExecutor
from core.logger import getLogger, setupLogging
from core.sandbox import Sandbox
from memory.sessionManager import SessionManager

logger = getLogger("main")


class GitChatApp:
    """Owns the REPL and the objects scoped to one selected project."""

    def __init__(self, sandbox: Sandbox):
        self.settings = getSettings()
        self.sandbox = sandbox
        self.gate = ConfirmationGate(ui.confirmDestructive)
        self.executor = CommandExecutor(sandbox, self.gate)
        bindExecutor(self.executor)
        self.sessions = SessionManager(sandbox)
        self.agent = self._buildAgent()

    def _buildAgent(self, provider: str | None = None) -> GitChatAgent:
        return GitChatAgent(
            sandbox=self.sandbox,
            onToolStart=ui.printToolStart,
            onToolEnd=ui.printToolEnd,
            provider=provider,
        )

    def _githubBackendLabel(self) -> str:
        if CommandExecutor.isAvailable("gh"):
            return "gh CLI"
        return "REST API" if self.settings.githubToken else "unavailable (no gh CLI, no GITHUB_TOKEN)"

    def start(self) -> None:
        ui.printBanner(
            model=self.agent.modelLabel,
            project=str(self.sandbox.projectRoot),
            backend=self._githubBackendLabel(),
        )
        if not self.sandbox.isGitRepo:
            ui.printWarning("This folder is not a git repository yet. Ask me to initialise one.")
        self._loop()

    # ------------------------------------------------------------- commands

    def _handleCommand(self, raw: str) -> bool:
        """Handle a /command. Returns False when the app should exit."""
        parts = raw.split()
        command, args = parts[0].lower(), parts[1:]

        if command in {"/exit", "/quit"}:
            return False

        if command == "/help":
            ui.printHelp()
        elif command == "/status":
            ui.printInfo(f"Project: {self.sandbox.describe()}")
            ui.printInfo(f"Model:   {self.agent.modelLabel}")
            ui.printInfo(f"Memory:  {self.sessions.stats()}")
            ui.printInfo(f"GitHub:  {self._githubBackendLabel()}")
        elif command == "/sessions":
            saved = self.sessions.listSessions()
            if not saved:
                ui.printInfo("No previous sessions for this project.")
            else:
                ui.printTable(
                    "Sessions",
                    ["Id", "Started", "Turns", "First message"],
                    [[s.id, s.startedAt, str(len(s.turns)), s.title] for s in saved],
                )
        elif command == "/resume":
            if not args:
                ui.printError("Usage: /resume <sessionId>")
            elif self.sessions.resume(args[0]):
                ui.printSuccess(f"Resumed session {args[0]} ({len(self.sessions.session.turns)} turns).")
            else:
                ui.printError(f"No session '{args[0]}' found for this project.")
        elif command == "/new":
            session = self.sessions.startNew()
            ui.printSuccess(f"Started session {session.id}.")
        elif command == "/model":
            if not args or args[0].lower() not in {"openai", "anthropic"}:
                ui.printError("Usage: /model openai|anthropic")
            else:
                try:
                    self.agent = self._buildAgent(args[0].lower())
                    ui.printSuccess(f"Now using {self.agent.modelLabel}.")
                except ConfigError as exc:
                    ui.printError(str(exc))
        elif command == "/clear":
            ui.console.clear()
        else:
            ui.printError(f"Unknown command '{command}'. Try /help.")
        return True

    # ----------------------------------------------------------------- loop

    def _handleQuery(self, query: str) -> None:
        memoryContext = self.sessions.buildContext(query)
        result = self.agent.run(query, memoryContext)

        toolsUsed = result.get("toolsUsed", [])
        footer = (
            f"{len(toolsUsed)} tool call(s): {', '.join(dict.fromkeys(toolsUsed))}"
            if toolsUsed
            else "no tools needed"
        )
        ui.printAnswer(result["answer"], footer)
        self.sessions.recordTurn(query, result["answer"], toolsUsed)

    def _loop(self) -> None:
        while True:
            try:
                query = ui.askQuery().strip()
            except (KeyboardInterrupt, EOFError):
                ui.printInfo("Goodbye.")
                return

            if not query:
                continue
            if query.startswith("/"):
                if not self._handleCommand(query):
                    ui.printInfo("Goodbye.")
                    return
                continue

            try:
                self._handleQuery(query)
            except KeyboardInterrupt:
                ui.printWarning("Request cancelled.")
            except GitChatError as exc:
                ui.printError(str(exc))
                logger.warning("Handled error during query: %s", exc)
            except Exception as exc:  # a bug must not kill an interactive session
                ui.printError(f"Unexpected error: {type(exc).__name__}: {exc}")
                logger.exception("Unhandled error during query")


def main() -> int:
    setupLogging()
    settings = getSettings()
    settings.ensureDirs()

    if not settings.availableProviders():
        ui.printError("No LLM API key found.")
        ui.printInfo("Copy .env.example to .env and set OPENAI_API_KEY or ANTHROPIC_API_KEY.")
        return 1

    try:
        sandbox = selectProject()
    except (KeyboardInterrupt, EOFError):
        return 0

    if sandbox is None:
        ui.printInfo("No project selected. Goodbye.")
        return 0

    try:
        GitChatApp(sandbox).start()
    except ConfigError as exc:
        ui.printError(str(exc))
        return 1
    except Exception as exc:
        ui.printError(f"Fatal error: {type(exc).__name__}: {exc}")
        logger.exception("Fatal startup error")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

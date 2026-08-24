"""Chat sessions and long-term recall, scoped per project.

Recent turns are replayed verbatim for conversational continuity, while older
turns are retrieved semantically. That keeps prompt size bounded no matter how
long a session runs.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from config.settings import getSettings
from core.logger import getLogger
from core.sandbox import Sandbox
from memory.vectorStore import LocalVectorStore

logger = getLogger("memory.session")


@dataclass
class Turn:
    query: str
    answer: str
    toolsUsed: list[str] = field(default_factory=list)
    createdAt: str = ""

    def summary(self) -> str:
        tools = f" (tools: {', '.join(self.toolsUsed)})" if self.toolsUsed else ""
        return f"User: {self.query}\nAssistant: {self.answer}{tools}"


@dataclass
class Session:
    id: str
    projectSlug: str
    projectPath: str
    startedAt: str
    turns: list[Turn] = field(default_factory=list)

    def toDict(self) -> dict:
        data = asdict(self)
        data["turns"] = [asdict(turn) for turn in self.turns]
        return data

    @classmethod
    def fromDict(cls, data: dict) -> "Session":
        turns = [Turn(**turn) for turn in data.get("turns", [])]
        return cls(
            id=data["id"],
            projectSlug=data["projectSlug"],
            projectPath=data.get("projectPath", ""),
            startedAt=data.get("startedAt", ""),
            turns=turns,
        )

    @property
    def title(self) -> str:
        return self.turns[0].query[:60] if self.turns else "(empty session)"


class SessionManager:
    """Owns one session's persistence plus the project's shared memory index."""

    def __init__(self, sandbox: Sandbox):
        self.settings = getSettings()
        self.sandbox = sandbox
        self.sessionsDir: Path = self.settings.dataDir / "sessions" / sandbox.slug
        self.sessionsDir.mkdir(parents=True, exist_ok=True)
        self.store = LocalVectorStore(self.settings.dataDir / "vectordb" / sandbox.slug)
        self.session: Session = self._createSession()

    def _createSession(self) -> Session:
        return Session(
            id=datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6],
            projectSlug=self.sandbox.slug,
            projectPath=str(self.sandbox.projectRoot),
            startedAt=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    @property
    def sessionPath(self) -> Path:
        return self.sessionsDir / f"{self.session.id}.json"

    def listSessions(self) -> list[Session]:
        sessions = []
        for path in sorted(self.sessionsDir.glob("*.json"), reverse=True):
            try:
                sessions.append(Session.fromDict(json.loads(path.read_text("utf-8"))))
            except (OSError, ValueError, KeyError) as exc:
                logger.warning("Skipping unreadable session %s: %s", path.name, exc)
        return sessions

    def resume(self, sessionId: str) -> bool:
        path = self.sessionsDir / f"{sessionId}.json"
        if not path.exists():
            return False
        try:
            self.session = Session.fromDict(json.loads(path.read_text("utf-8")))
            logger.info("Resumed session %s with %d turns", sessionId, len(self.session.turns))
            return True
        except (OSError, ValueError, KeyError) as exc:
            logger.error("Could not resume session %s: %s", sessionId, exc)
            return False

    def startNew(self) -> Session:
        self.session = self._createSession()
        return self.session

    def recordTurn(self, query: str, answer: str, toolsUsed: list[str] | None = None) -> None:
        turn = Turn(
            query=query,
            answer=answer,
            toolsUsed=toolsUsed or [],
            createdAt=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        self.session.turns.append(turn)
        self._persistSession()
        self.store.add(
            turn.summary(),
            metadata={"sessionId": self.session.id, "createdAt": turn.createdAt, "tools": turn.toolsUsed},
        )

    def _persistSession(self) -> None:
        try:
            self.sessionPath.write_text(
                json.dumps(self.session.toDict(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError as exc:
            logger.error("Failed to persist session %s: %s", self.session.id, exc)

    def recentTurns(self, count: int | None = None) -> list[Turn]:
        limit = count if count is not None else self.settings.recentTurns
        return self.session.turns[-limit:] if limit > 0 else []

    def buildContext(self, query: str) -> str:
        """Assemble the memory block injected into the system prompt."""
        recent = self.recentTurns()
        recentIds = {turn.summary() for turn in recent}

        recalled = [
            (record, score)
            for record, score in self.store.search(query, topK=self.settings.memoryTopK)
            if record.text not in recentIds
        ]

        sections = []
        if recalled:
            lines = [f"- ({score:.2f}) {record.text}" for record, score in recalled]
            sections.append("Relevant earlier context from this project:\n" + "\n".join(lines))
        if recent:
            lines = [turn.summary() for turn in recent]
            sections.append("Recent conversation:\n" + "\n\n".join(lines))
        return "\n\n".join(sections)

    def stats(self) -> str:
        return (
            f"session {self.session.id} | {len(self.session.turns)} turns | "
            f"{len(self.store)} memories stored"
        )

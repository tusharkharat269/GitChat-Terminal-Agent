"""Destructive-command policy and the confirmation gate.

Classification is argv-based rather than string-matched, so a commit message
containing the words "force push" can never trip the guard, and a real
`git push --force` can never slip past it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from core.logger import getLogger

logger = getLogger("confirm")

ConfirmFn = Callable[[str, str], bool]


@dataclass(frozen=True)
class Risk:
    reason: str
    impact: str


def _hasAny(args: list[str], flags: set[str]) -> bool:
    return any(arg in flags for arg in args)


def classifyGit(args: list[str]) -> Risk | None:
    """Return a Risk when this git argv can destroy work, else None."""
    if not args:
        return None

    command, rest = args[0], args[1:]

    if command == "push":
        if _hasAny(rest, {"--force", "-f", "--force-with-lease", "--mirror"}):
            return Risk("force push", "Can overwrite commits on the remote branch for everyone.")
        if _hasAny(rest, {"--delete", "-d"}):
            return Risk("delete remote branch", "Removes a branch from the remote.")
    elif command == "reset" and _hasAny(rest, {"--hard"}):
        return Risk("hard reset", "Permanently discards all uncommitted changes.")
    elif command == "clean" and _hasAny(rest, {"-f", "-fd", "-fdx", "-xdf", "--force"}):
        return Risk("clean untracked files", "Permanently deletes untracked files.")
    elif command == "checkout" and _hasAny(rest, {"-f", "--force"}):
        return Risk("force checkout", "Discards local modifications to tracked files.")
    elif command == "branch" and _hasAny(rest, {"-D", "--delete", "-d"}):
        return Risk("delete branch", "Removes a branch; unmerged commits may become unreachable.")
    elif command == "restore":
        return Risk("restore files", "Overwrites working-tree changes with committed content.")
    elif command in {"rebase", "cherry-pick", "revert"} and not _hasAny(rest, {"--abort", "--continue", "--skip"}):
        return Risk(f"{command}", "Rewrites or replays commit history.")
    elif command == "stash" and (not rest or rest[0] in {"drop", "clear", "pop"}):
        action = rest[0] if rest else "push"
        if action in {"drop", "clear"}:
            return Risk(f"stash {action}", "Permanently discards stashed changes.")
    elif command == "tag" and _hasAny(rest, {"-d", "--delete"}):
        return Risk("delete tag", "Removes a tag reference.")
    elif command in {"filter-branch", "gc"}:
        return Risk(command, "Rewrites or prunes repository history.")
    elif command == "remote" and len(rest) > 0 and rest[0] in {"remove", "rm", "set-url"}:
        return Risk(f"remote {rest[0]}", "Changes where the repository pushes and pulls from.")

    return None


def classifyGh(args: list[str]) -> Risk | None:
    """Return a Risk when this gh argv performs an irreversible remote action."""
    if len(args) < 2:
        return None

    resource, action = args[0], args[1]
    risky = {
        ("repo", "delete"): Risk("delete repository", "Irreversibly deletes the GitHub repository."),
        ("repo", "archive"): Risk("archive repository", "Makes the repository read-only."),
        ("pr", "merge"): Risk("merge pull request", "Merges code into the base branch."),
        ("pr", "close"): Risk("close pull request", "Closes an open pull request."),
        ("release", "delete"): Risk("delete release", "Removes a published release."),
        ("issue", "delete"): Risk("delete issue", "Irreversibly deletes an issue."),
    }
    return risky.get((resource, action))


def classify(binary: str, args: list[str]) -> Risk | None:
    if binary == "git":
        return classifyGit(args)
    if binary == "gh":
        return classifyGh(args)
    return None


class ConfirmationGate:
    """Holds the interactive confirm callback; denies by default.

    Defaulting to denial means a misconfigured or non-interactive run can never
    silently execute a destructive command.
    """

    def __init__(self, confirmFn: ConfirmFn | None = None):
        self._confirmFn = confirmFn

    def setHandler(self, confirmFn: ConfirmFn) -> None:
        self._confirmFn = confirmFn

    def check(self, binary: str, args: list[str]) -> Risk | None:
        risk = classify(binary, args)
        if risk is None:
            return None

        commandLine = f"{binary} {' '.join(args)}"
        if self._confirmFn is None:
            logger.warning("Destructive command blocked (no handler): %s", commandLine)
            return risk

        logger.info("Requesting confirmation for: %s", commandLine)
        approved = self._confirmFn(f"{risk.reason} - {risk.impact}", commandLine)
        logger.info("Confirmation %s for: %s", "granted" if approved else "denied", commandLine)
        return None if approved else risk

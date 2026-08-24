"""Git operations exposed to the LLM as structured tools.

Each tool returns a human/LLM readable transcript of the command it ran, and
converts failures into descriptive text instead of raising, so the agent can
observe the error and self-correct on the next turn.
"""

from __future__ import annotations

from langchain_core.tools import tool

from core.context import getExecutor, getSandbox
from core.exceptions import GitChatError
from core.logger import getLogger

logger = getLogger("tools.git")


def _assertNotFlag(value: str, fieldName: str) -> str:
    """Reject values that git would parse as an option rather than a ref."""
    cleaned = (value or "").strip()
    if cleaned.startswith("-"):
        raise GitChatError(
            f"Invalid {fieldName}: '{cleaned}' looks like a command-line flag",
            code="E_BAD_ARGUMENT",
            details="Refs and names must not begin with '-'.",
        )
    return cleaned


def _runGit(args: list[str], timeout: int | None = None) -> str:
    try:
        return getExecutor().git(args, timeout=timeout).render()
    except GitChatError as exc:
        logger.warning("git tool failed: %s", exc)
        return f"ERROR {exc}"


@tool
def gitStatus() -> str:
    """Show the working tree status: staged, unstaged and untracked files, plus the current branch."""
    return _runGit(["status", "--short", "--branch"])


@tool
def gitCurrentBranch() -> str:
    """Show the name of the branch currently checked out."""
    return _runGit(["rev-parse", "--abbrev-ref", "HEAD"])


@tool
def gitDiff(pathspec: str = "", staged: bool = False, statOnly: bool = False) -> str:
    """Show changes in the working tree.

    Args:
        pathspec: Optional file or directory (relative to the project root) to limit the diff to.
        staged: When true, show staged changes (what would be committed) instead of unstaged ones.
        statOnly: When true, show only a summary of changed files rather than full content.
    """
    args = ["diff"]
    if staged:
        args.append("--staged")
    if statOnly:
        args.append("--stat")
    if pathspec:
        try:
            args += ["--", *getSandbox().validatePathArgs([pathspec])]
        except GitChatError as exc:
            return f"ERROR {exc}"
    return _runGit(args)


@tool
def gitLog(maxCount: int = 15, oneline: bool = True, pathspec: str = "", author: str = "") -> str:
    """Show commit history.

    Args:
        maxCount: How many commits to return (capped at 100).
        oneline: Compact one-line-per-commit format when true, full detail when false.
        pathspec: Optional file or directory to limit history to.
        author: Optional author name or email substring to filter by.
    """
    count = max(1, min(int(maxCount), 100))
    args = ["log", f"-{count}", "--date=short"]
    args.append("--pretty=format:%h %ad %an: %s" if oneline else "--stat")
    if author:
        args.append(f"--author={author}")
    if pathspec:
        try:
            args += ["--", *getSandbox().validatePathArgs([pathspec])]
        except GitChatError as exc:
            return f"ERROR {exc}"
    return _runGit(args)


@tool
def gitShow(ref: str = "HEAD", statOnly: bool = True) -> str:
    """Show the details of a single commit.

    Args:
        ref: Commit hash, branch, tag or reference such as HEAD~2.
        statOnly: Show only the file summary rather than the full patch.
    """
    try:
        target = _assertNotFlag(ref or "HEAD", "ref")
    except GitChatError as exc:
        return f"ERROR {exc}"
    args = ["show", "--stat" if statOnly else "--patch", target]
    return _runGit(args)


@tool
def gitAdd(paths: list[str]) -> str:
    """Stage files for the next commit.

    Args:
        paths: Paths relative to the project root. Use ["."] to stage everything.
    """
    if not paths:
        return "ERROR [E_BAD_ARGUMENT] No paths supplied to stage."
    try:
        validated = getSandbox().validatePathArgs(paths)
    except GitChatError as exc:
        return f"ERROR {exc}"
    result = _runGit(["add", "--", *validated])
    return f"{result}\n\nResulting status:\n{_runGit(['status', '--short'])}"


@tool
def gitUnstage(paths: list[str]) -> str:
    """Remove files from the staging area while keeping their changes on disk.

    Args:
        paths: Paths relative to the project root.
    """
    try:
        validated = getSandbox().validatePathArgs(paths or ["."])
    except GitChatError as exc:
        return f"ERROR {exc}"
    return _runGit(["restore", "--staged", "--", *validated])


@tool
def gitCommit(message: str, stageAll: bool = False) -> str:
    """Create a commit from the staged changes.

    Args:
        message: The commit message. Write a clear, conventional-style subject line.
        stageAll: When true, stage all tracked modified files before committing.
    """
    if not (message or "").strip():
        return "ERROR [E_BAD_ARGUMENT] A commit message is required."
    args = ["commit", "-m", message]
    if stageAll:
        args.insert(1, "--all")
    return _runGit(args)


@tool
def gitListBranches(includeRemote: bool = False) -> str:
    """List branches in the repository.

    Args:
        includeRemote: Include remote-tracking branches as well as local ones.
    """
    args = ["branch", "--list", "-vv"]
    if includeRemote:
        args.append("--all")
    return _runGit(args)


@tool
def gitCreateBranch(name: str, checkout: bool = True, startPoint: str = "") -> str:
    """Create a new branch.

    Args:
        name: Name of the new branch.
        checkout: Switch to the new branch immediately.
        startPoint: Optional ref to branch from; defaults to the current HEAD.
    """
    try:
        branchName = _assertNotFlag(name, "branch name")
        if not branchName:
            return "ERROR [E_BAD_ARGUMENT] A branch name is required."
        args = ["checkout", "-b", branchName] if checkout else ["branch", branchName]
        if startPoint:
            args.append(_assertNotFlag(startPoint, "start point"))
    except GitChatError as exc:
        return f"ERROR {exc}"
    return _runGit(args)


@tool
def gitCheckout(ref: str) -> str:
    """Switch to an existing branch, tag or commit.

    Args:
        ref: The branch, tag or commit to check out.
    """
    try:
        target = _assertNotFlag(ref, "ref")
        if not target:
            return "ERROR [E_BAD_ARGUMENT] A ref is required."
    except GitChatError as exc:
        return f"ERROR {exc}"
    return _runGit(["checkout", target])


@tool
def gitMerge(branch: str, noFastForward: bool = False) -> str:
    """Merge another branch into the current branch.

    Args:
        branch: The branch to merge in.
        noFastForward: Always create a merge commit, even when a fast-forward is possible.
    """
    try:
        target = _assertNotFlag(branch, "branch")
    except GitChatError as exc:
        return f"ERROR {exc}"
    args = ["merge", "--no-edit"]
    if noFastForward:
        args.append("--no-ff")
    args.append(target)
    return _runGit(args)


@tool
def gitPull(remote: str = "origin", branch: str = "") -> str:
    """Fetch and integrate changes from a remote.

    Args:
        remote: The remote name, usually "origin".
        branch: Optional specific branch to pull; defaults to the tracked branch.
    """
    try:
        args = ["pull", _assertNotFlag(remote or "origin", "remote")]
        if branch:
            args.append(_assertNotFlag(branch, "branch"))
    except GitChatError as exc:
        return f"ERROR {exc}"
    return _runGit(args, timeout=180)


@tool
def gitPush(remote: str = "origin", branch: str = "", setUpstream: bool = False, force: bool = False) -> str:
    """Push commits to a remote. Force pushes require explicit user confirmation.

    Args:
        remote: The remote name, usually "origin".
        branch: Branch to push; defaults to the current branch.
        setUpstream: Set the remote branch as upstream for the current branch.
        force: Force-push with lease. Only use when the user explicitly asks to rewrite remote history.
    """
    try:
        args = ["push"]
        if setUpstream:
            args.append("--set-upstream")
        if force:
            args.append("--force-with-lease")
        args.append(_assertNotFlag(remote or "origin", "remote"))
        if branch:
            args.append(_assertNotFlag(branch, "branch"))
    except GitChatError as exc:
        return f"ERROR {exc}"
    return _runGit(args, timeout=180)


@tool
def gitFetch(remote: str = "origin", prune: bool = True) -> str:
    """Download objects and refs from a remote without merging them.

    Args:
        remote: The remote name, usually "origin".
        prune: Remove remote-tracking refs that no longer exist on the remote.
    """
    try:
        args = ["fetch", _assertNotFlag(remote or "origin", "remote")]
    except GitChatError as exc:
        return f"ERROR {exc}"
    if prune:
        args.append("--prune")
    return _runGit(args, timeout=180)


@tool
def gitStash(action: str = "push", message: str = "") -> str:
    """Save or restore work in progress.

    Args:
        action: One of "push", "pop", "list", "drop", "clear", "show".
        message: Optional description, used only with the "push" action.
    """
    allowed = {"push", "pop", "list", "drop", "clear", "show", "apply"}
    verb = (action or "push").strip().lower()
    if verb not in allowed:
        return f"ERROR [E_BAD_ARGUMENT] Unknown stash action '{action}'. Allowed: {sorted(allowed)}"
    args = ["stash", verb]
    if verb == "push" and message:
        args += ["-m", message]
    return _runGit(args)


@tool
def gitReset(mode: str = "mixed", ref: str = "HEAD") -> str:
    """Move the current branch pointer. A hard reset requires explicit user confirmation.

    Args:
        mode: One of "soft" (keep changes staged), "mixed" (keep changes unstaged), "hard" (discard changes).
        ref: The commit to reset to, e.g. HEAD~1.
    """
    allowed = {"soft", "mixed", "hard"}
    chosen = (mode or "mixed").strip().lower()
    if chosen not in allowed:
        return f"ERROR [E_BAD_ARGUMENT] Unknown reset mode '{mode}'. Allowed: {sorted(allowed)}"
    try:
        target = _assertNotFlag(ref or "HEAD", "ref")
    except GitChatError as exc:
        return f"ERROR {exc}"
    return _runGit(["reset", f"--{chosen}", target])


@tool
def gitRemotes() -> str:
    """List the configured remotes and their URLs."""
    return _runGit(["remote", "-v"])


@tool
def gitInit(initialBranch: str = "main") -> str:
    """Initialise a new git repository in the project folder.

    Args:
        initialBranch: Name for the first branch.
    """
    try:
        branch = _assertNotFlag(initialBranch or "main", "branch name")
    except GitChatError as exc:
        return f"ERROR {exc}"
    return _runGit(["init", "--initial-branch", branch])


@tool
def listProjectFiles(subPath: str = ".", includeIgnored: bool = False) -> str:
    """List files tracked in the repository, optionally under a subdirectory.

    Args:
        subPath: Directory relative to the project root.
        includeIgnored: Include untracked and ignored files.
    """
    try:
        validated = getSandbox().validatePathArgs([subPath or "."])
    except GitChatError as exc:
        return f"ERROR {exc}"
    args = ["ls-files"]
    if includeIgnored:
        args += ["--others", "--cached", "--exclude-standard"]
    args += ["--", *validated]
    return _runGit(args)


@tool
def readProjectFile(path: str, maxLines: int = 200) -> str:
    """Read a text file from the project, for example to write an accurate commit message.

    Args:
        path: File path relative to the project root.
        maxLines: Maximum number of lines to return.
    """
    try:
        resolved = getSandbox().resolvePath(path)
    except GitChatError as exc:
        return f"ERROR {exc}"

    if not resolved.is_file():
        return f"ERROR [E_NOT_A_FILE] '{path}' is not a readable file."
    try:
        with resolved.open("r", encoding="utf-8", errors="replace") as handle:
            lines = [next(handle, None) for _ in range(max(1, min(int(maxLines), 1000)))]
    except OSError as exc:
        return f"ERROR [E_READ_FAILED] Could not read '{path}': {exc}"

    content = "".join(line for line in lines if line is not None)
    return f"--- {path} ---\n{content}" if content else f"'{path}' is empty."


GIT_TOOLS = [
    gitStatus,
    gitCurrentBranch,
    gitDiff,
    gitLog,
    gitShow,
    gitAdd,
    gitUnstage,
    gitCommit,
    gitListBranches,
    gitCreateBranch,
    gitCheckout,
    gitMerge,
    gitPull,
    gitPush,
    gitFetch,
    gitStash,
    gitReset,
    gitRemotes,
    gitInit,
    listProjectFiles,
    readProjectFile,
]

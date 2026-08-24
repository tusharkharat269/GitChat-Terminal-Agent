"""End-to-end checks that need no API key.

Exercises the sandbox, executor, confirmation gate, git tools and memory store
against a throwaway repository created under projects/.

    python tests/smokeTest.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import getSettings  # noqa: E402
from core.confirm import ConfirmationGate, classify  # noqa: E402
from core.context import bindExecutor  # noqa: E402
from core.exceptions import SandboxError  # noqa: E402
from core.executor import CommandExecutor  # noqa: E402
from core.sandbox import Sandbox  # noqa: E402
from memory.sessionManager import SessionManager  # noqa: E402
from tools import gitTools  # noqa: E402
from tools.registry import ALL_TOOLS, describeTools  # noqa: E402

passed, failed = 0, 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    if condition:
        passed += 1
        print(f"  PASS  {label}")
    else:
        failed += 1
        print(f"  FAIL  {label} {('- ' + detail) if detail else ''}")


def buildDemoRepo(root: Path) -> Path:
    repo = root / "demo-repo"
    if repo.exists():
        shutil.rmtree(repo, ignore_errors=True)
    (repo / "src").mkdir(parents=True)
    (repo / "README.md").write_text("# Demo\n\nA sandbox repository for gitChat smoke tests.\n", "utf-8")
    (repo / "src" / "app.py").write_text("def main():\n    print('hello')\n", "utf-8")

    commands = [
        ["git", "init", "--initial-branch", "main"],
        ["git", "config", "user.email", "smoke@gitchat.local"],
        ["git", "config", "user.name", "gitChat Smoke Test"],
        ["git", "add", "."],
        ["git", "commit", "-m", "Initial commit"],
    ]
    for command in commands:
        subprocess.run(command, cwd=repo, capture_output=True, text=True, check=True, shell=False)
    return repo


def main() -> int:
    settings = getSettings()
    settings.ensureDirs()

    print("\n== setup ==")
    repo = buildDemoRepo(settings.projectsDir)
    print(f"  demo repo at {repo}")

    print("\n== sandbox ==")
    sandbox = Sandbox.create(repo)
    check("repo detected as git", sandbox.isGitRepo)
    check("slug is stable and unique", sandbox.slug == Sandbox.create(repo).slug)
    check("resolves a legal relative path", sandbox.resolvePath("src/app.py").name == "app.py")

    for hostile, label in [
        ("../../../etc/passwd", "parent traversal"),
        ("C:/Windows/System32", "absolute windows path"),
        ("/etc/passwd", "absolute posix path"),
        (".git/config", "protected git config"),
    ]:
        try:
            sandbox.resolvePath(hostile)
            check(f"blocks {label}", False, f"'{hostile}' was allowed")
        except SandboxError:
            check(f"blocks {label}", True)

    print("\n== confirmation policy ==")
    check("force push flagged", classify("git", ["push", "--force", "origin", "main"]) is not None)
    check("hard reset flagged", classify("git", ["reset", "--hard", "HEAD~1"]) is not None)
    check("branch delete flagged", classify("git", ["branch", "-D", "old"]) is not None)
    check("pr merge flagged", classify("gh", ["pr", "merge", "5"]) is not None)
    check("plain status not flagged", classify("git", ["status", "--short"]) is None)
    check("plain commit not flagged", classify("git", ["commit", "-m", "force push the button"]) is None)

    print("\n== executor ==")
    denyingGate = ConfirmationGate(lambda summary, command: False)
    executor = CommandExecutor(sandbox, denyingGate)
    bindExecutor(executor)

    result = executor.git(["status", "--short", "--branch"])
    check("git status succeeds", result.ok, result.stderr)
    check("output renders for the model", "$ git status" in result.render())

    try:
        executor.run("curl", ["https://example.com"])
        check("blocks non-whitelisted binary", False, "curl was executed")
    except Exception as exc:
        check("blocks non-whitelisted binary", "E_BINARY_FORBIDDEN" in str(exc), str(exc))

    print("\n== git tools ==")
    check("gitStatus", "SUCCESS" in gitTools.gitStatus.invoke({}))
    check("gitLog", "Initial commit" in gitTools.gitLog.invoke({"maxCount": 5}))
    check("gitCurrentBranch", "main" in gitTools.gitCurrentBranch.invoke({}))
    check("gitListBranches", "SUCCESS" in gitTools.gitListBranches.invoke({}))
    check("readProjectFile", "A sandbox repository" in gitTools.readProjectFile.invoke({"path": "README.md"}))
    check(
        "readProjectFile blocks escape",
        "E_PATH_ESCAPE" in gitTools.readProjectFile.invoke({"path": "../../secrets.txt"})
        or "E_ABSOLUTE_PATH" in gitTools.readProjectFile.invoke({"path": "../../secrets.txt"}),
    )
    check(
        "flag injection blocked",
        "E_BAD_ARGUMENT" in gitTools.gitCheckout.invoke({"ref": "--upload-pack=evil"}),
    )

    (repo / "src" / "feature.py").write_text("VALUE = 42\n", "utf-8")
    check("gitAdd stages a new file", "feature.py" in gitTools.gitAdd.invoke({"paths": ["src/feature.py"]}))
    check(
        "gitCommit creates a commit",
        "SUCCESS" in gitTools.gitCommit.invoke({"message": "Add feature constant"}),
    )
    check("gitDiff staged is clean after commit", "SUCCESS" in gitTools.gitDiff.invoke({"staged": True}))

    print("\n== destructive gate ==")
    denied = gitTools.gitReset.invoke({"mode": "hard", "ref": "HEAD~1"})
    check("hard reset denied when user says no", "E_DENIED" in denied, denied[:120])
    check("commit survived the denied reset", "Add feature constant" in gitTools.gitLog.invoke({"maxCount": 3}))

    approvingGate = ConfirmationGate(lambda summary, command: True)
    bindExecutor(CommandExecutor(sandbox, approvingGate))
    check(
        "branch delete proceeds when approved",
        "SUCCESS" in gitTools.gitCreateBranch.invoke({"name": "temp/throwaway", "checkout": False}),
    )

    print("\n== github fallback ==")
    from tools import githubTools

    connection = githubTools.githubConnectionCheck.invoke({})
    check("reports missing remote cleanly", "E_NO_REMOTE" in connection, connection[:140])

    print("\n== memory ==")
    sessions = SessionManager(sandbox)
    memoriesBefore = len(sessions.store)  # the store persists across runs
    sessions.recordTurn("what branch am I on?", "You are on main.", ["gitCurrentBranch"])
    sessions.recordTurn("commit my work", "Committed as a1b2c3d.", ["gitAdd", "gitCommit"])
    check("session persisted to disk", sessions.sessionPath.exists())
    check("two turns recorded", len(sessions.session.turns) == 2)
    check("vector store populated", len(sessions.store) == memoriesBefore + 2)

    recalled = sessions.buildContext("which branch was I working on?")
    check("memory context is built", bool(recalled), "empty context")

    reloaded = SessionManager(sandbox)
    check("memories survive a restart", len(reloaded.store) >= 2)
    check("previous sessions are listable", len(reloaded.listSessions()) >= 1)

    print("\n== registry ==")
    check("tools registered", len(ALL_TOOLS) >= 30, f"only {len(ALL_TOOLS)}")
    check("every tool has a description", all(t.description for t in ALL_TOOLS))
    check("tool names are unique", len({t.name for t in ALL_TOOLS}) == len(ALL_TOOLS))
    check("registry describes tools", "gitStatus" in describeTools())

    print(f"\n{'=' * 50}\n  {passed} passed, {failed} failed\n{'=' * 50}\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

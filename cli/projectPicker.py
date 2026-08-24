"""Interactive selection of the repository the agent will be confined to."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from config.settings import getSettings
from core.exceptions import SandboxError
from core.executor import NON_INTERACTIVE_ENV
from core.logger import getLogger
from core.sandbox import Sandbox
from cli import console as ui

logger = getLogger("cli.picker")


def readHeadBranch(projectPath: Path) -> str:
    """Read the checked-out branch straight from .git/HEAD, avoiding a subprocess per project."""
    headFile = projectPath / ".git" / "HEAD"
    if not headFile.is_file():
        return "-"
    try:
        content = headFile.read_text(encoding="utf-8").strip()
    except OSError:
        return "-"
    if content.startswith("ref:"):
        return content.rsplit("/", 1)[-1]
    return f"detached@{content[:7]}"


def listCandidates(projectsDir: Path) -> list[Path]:
    if not projectsDir.exists():
        return []
    return sorted(
        (path for path in projectsDir.iterdir() if path.is_dir() and not path.name.startswith(".")),
        key=lambda path: path.name.lower(),
    )


def _renderTable(candidates: list[Path]) -> None:
    rows = [
        [
            str(index),
            path.name,
            "yes" if (path / ".git").exists() else "no",
            readHeadBranch(path),
        ]
        for index, path in enumerate(candidates, start=1)
    ]
    ui.printTable("Projects", ["#", "Name", "Git repo", "Branch"], rows)


def cloneRepository(projectsDir: Path) -> Path | None:
    """Clone a repository into projects/ so it can then be selected."""
    url = ui.askQuery("Repository URL to clone").strip()
    if not url:
        return None
    if url.startswith("-"):
        ui.printError("Invalid repository URL.")
        return None

    projectsDir.mkdir(parents=True, exist_ok=True)
    ui.printInfo(f"Cloning into {projectsDir} ...")
    env = os.environ.copy()
    env.update(NON_INTERACTIVE_ENV)
    try:
        result = subprocess.run(
            ["git", "clone", url],
            cwd=projectsDir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            shell=False,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        ui.printError(f"Clone failed: {exc}")
        return None

    if result.returncode != 0:
        ui.printError(f"Clone failed: {(result.stderr or '').strip()[:400]}")
        return None

    ui.printSuccess("Clone complete.")
    candidates = listCandidates(projectsDir)
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def selectProject() -> Sandbox | None:
    """Prompt until the user picks a valid project, or bails out."""
    settings = getSettings()
    projectsDir = settings.projectsDir
    projectsDir.mkdir(parents=True, exist_ok=True)

    while True:
        candidates = listCandidates(projectsDir)
        if candidates:
            _renderTable(candidates)
        else:
            ui.printWarning(f"No projects found in {projectsDir}")

        ui.printInfo("Enter a number to select, [bold]c[/bold] to clone, [bold]p[/bold] for a custom path, [bold]q[/bold] to quit.")
        choice = ui.askQuery("Select project").strip().lower()

        if choice in {"q", "quit", "exit"}:
            return None

        if choice == "c":
            cloned = cloneRepository(projectsDir)
            if cloned:
                try:
                    return Sandbox.create(cloned)
                except SandboxError as exc:
                    ui.printError(str(exc))
            continue

        if choice == "p":
            customPath = ui.askQuery("Absolute path to the project").strip().strip('"')
            if not customPath:
                continue
            try:
                sandbox = Sandbox.create(customPath)
            except SandboxError as exc:
                ui.printError(str(exc))
                continue
            ui.printWarning("This project sits outside the projects/ folder; gitChat will still confine every operation to it.")
            return sandbox

        if choice.isdigit() and 1 <= int(choice) <= len(candidates):
            try:
                return Sandbox.create(candidates[int(choice) - 1])
            except SandboxError as exc:
                ui.printError(str(exc))
                continue

        ui.printError("Invalid selection, try again.")

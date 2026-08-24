"""GitHub operations exposed to the LLM.

The `gh` CLI is preferred because it reuses the user's existing login; when it
is missing or unauthenticated each tool transparently falls back to the REST
API. Destructive actions pass through the same confirmation gate on both paths.
"""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.tools import tool

from core.context import getExecutor
from core.exceptions import ConfirmationDenied, GitChatError
from core.executor import CommandExecutor
from core.logger import getLogger
from tools.githubClient import detectRepository, getRestClient

logger = getLogger("tools.github")

_ghUsableCache: dict[str, bool] = {}


def _ghUsable() -> bool:
    """True when the gh CLI is installed and logged in (result cached per project)."""
    executor = getExecutor()
    key = str(executor.sandbox.projectRoot)
    if key in _ghUsableCache:
        return _ghUsableCache[key]

    usable = False
    if CommandExecutor.isAvailable("gh"):
        try:
            usable = executor.gh(["auth", "status"], timeout=20).ok
        except GitChatError as exc:
            logger.info("gh CLI unusable, falling back to REST: %s", exc)
    _ghUsableCache[key] = usable
    logger.info("GitHub backend for %s: %s", key, "gh CLI" if usable else "REST API")
    return usable


def _runGithub(ghArgs: list[str], restFn: Callable[[], str]) -> str:
    """Run through gh CLI when possible, otherwise REST, gating destructive ops once."""
    executor = getExecutor()

    if _ghUsable():
        try:
            return executor.gh(ghArgs, timeout=90).render()
        except ConfirmationDenied as exc:
            return f"ERROR {exc}"
        except GitChatError as exc:
            logger.warning("gh CLI failed (%s); retrying via REST", exc)
            _ghUsableCache[str(executor.sandbox.projectRoot)] = False

    risk = executor.gate.check("gh", ghArgs)
    if risk is not None:
        return f"ERROR [E_DENIED] Operation cancelled by user: {risk.reason}. {risk.impact}"

    try:
        return restFn()
    except GitChatError as exc:
        logger.warning("GitHub REST call failed: %s", exc)
        return f"ERROR {exc}"


def _asInt(value: Any, fieldName: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise GitChatError(
            f"Invalid {fieldName}: '{value}' is not a number", code="E_BAD_ARGUMENT"
        ) from exc
    if number <= 0:
        raise GitChatError(f"Invalid {fieldName}: must be positive", code="E_BAD_ARGUMENT")
    return number


def _currentBranch() -> str:
    result = getExecutor().git(["rev-parse", "--abbrev-ref", "HEAD"])
    return result.stdout.strip() if result.ok else ""


def _formatIssueLike(items: list[dict], kind: str) -> str:
    if not items:
        return f"No {kind} found."
    lines = []
    for item in items:
        labels = ", ".join(label["name"] for label in item.get("labels", []) if isinstance(label, dict))
        suffix = f" [{labels}]" if labels else ""
        author = (item.get("user") or {}).get("login", "unknown")
        lines.append(f"#{item['number']} ({item.get('state')}) {item.get('title')} - @{author}{suffix}")
    return f"{len(items)} {kind}:\n" + "\n".join(lines)


@tool
def githubRepoInfo() -> str:
    """Show details about the GitHub repository connected to this project, including which backend is in use."""

    def viaRest() -> str:
        client = getRestClient()
        data = client.request("GET", "/repos/{repo}")
        return (
            f"Repository: {data.get('full_name')}\n"
            f"Description: {data.get('description') or '(none)'}\n"
            f"Default branch: {data.get('default_branch')}\n"
            f"Visibility: {data.get('visibility')}\n"
            f"Open issues: {data.get('open_issues_count')} | Stars: {data.get('stargazers_count')}\n"
            f"URL: {data.get('html_url')}\n"
            f"(via REST API)"
        )

    return _runGithub(["repo", "view"], viaRest)


@tool
def githubListPullRequests(state: str = "open", limit: int = 20) -> str:
    """List pull requests.

    Args:
        state: One of "open", "closed", "all".
        limit: Maximum number of pull requests to return.
    """
    chosen = (state or "open").lower()
    if chosen not in {"open", "closed", "all"}:
        return f"ERROR [E_BAD_ARGUMENT] Invalid state '{state}'. Use open, closed or all."
    count = max(1, min(int(limit), 100))

    def viaRest() -> str:
        client = getRestClient()
        data = client.request("GET", "/repos/{repo}/pulls", params={"state": chosen, "per_page": count})
        return _formatIssueLike(data, "pull requests")

    return _runGithub(["pr", "list", "--state", chosen, "--limit", str(count)], viaRest)


@tool
def githubViewPullRequest(number: int) -> str:
    """Show the details of one pull request.

    Args:
        number: The pull request number.
    """
    try:
        prNumber = _asInt(number, "pull request number")
    except GitChatError as exc:
        return f"ERROR {exc}"

    def viaRest() -> str:
        data = getRestClient().request("GET", f"/repos/{{repo}}/pulls/{prNumber}")
        return (
            f"PR #{data['number']}: {data['title']}\n"
            f"State: {data['state']} | Draft: {data.get('draft')} | Mergeable: {data.get('mergeable')}\n"
            f"{data['head']['ref']} -> {data['base']['ref']} by @{data['user']['login']}\n"
            f"Commits: {data.get('commits')} | +{data.get('additions')} -{data.get('deletions')}\n"
            f"URL: {data['html_url']}\n\n{data.get('body') or '(no description)'}"
        )

    return _runGithub(["pr", "view", str(prNumber)], viaRest)


@tool
def githubCreatePullRequest(
    title: str, body: str = "", base: str = "", head: str = "", draft: bool = False
) -> str:
    """Open a pull request from a branch.

    Args:
        title: Pull request title.
        body: Description in markdown.
        base: Branch to merge into; defaults to the repository default branch.
        head: Branch containing the changes; defaults to the current branch.
        draft: Open as a draft pull request.
    """
    if not (title or "").strip():
        return "ERROR [E_BAD_ARGUMENT] A pull request title is required."

    sourceBranch = (head or _currentBranch()).strip()
    if not sourceBranch or sourceBranch == "HEAD":
        return "ERROR [E_NO_BRANCH] Could not determine the source branch. Check out a branch first."

    ghArgs = ["pr", "create", "--title", title, "--body", body or ""]
    if base:
        ghArgs += ["--base", base]
    ghArgs += ["--head", sourceBranch]
    if draft:
        ghArgs.append("--draft")

    def viaRest() -> str:
        client = getRestClient()
        targetBase = base or client.request("GET", "/repos/{repo}").get("default_branch", "main")
        data = client.request(
            "POST",
            "/repos/{repo}/pulls",
            json={
                "title": title,
                "body": body or "",
                "base": targetBase,
                "head": sourceBranch,
                "draft": bool(draft),
            },
        )
        return f"Created PR #{data['number']}: {data['title']}\n{data['html_url']}"

    return _runGithub(ghArgs, viaRest)


@tool
def githubMergePullRequest(number: int, method: str = "merge") -> str:
    """Merge a pull request. Requires explicit user confirmation.

    Args:
        number: The pull request number.
        method: One of "merge", "squash", "rebase".
    """
    chosen = (method or "merge").lower()
    if chosen not in {"merge", "squash", "rebase"}:
        return f"ERROR [E_BAD_ARGUMENT] Invalid merge method '{method}'."
    try:
        prNumber = _asInt(number, "pull request number")
    except GitChatError as exc:
        return f"ERROR {exc}"

    def viaRest() -> str:
        data = getRestClient().request(
            "PUT", f"/repos/{{repo}}/pulls/{prNumber}/merge", json={"merge_method": chosen}
        )
        return f"Merged PR #{prNumber}: {data.get('message', 'done')}"

    return _runGithub(["pr", "merge", str(prNumber), f"--{chosen}"], viaRest)


@tool
def githubListIssues(state: str = "open", limit: int = 20) -> str:
    """List issues in the repository.

    Args:
        state: One of "open", "closed", "all".
        limit: Maximum number of issues to return.
    """
    chosen = (state or "open").lower()
    if chosen not in {"open", "closed", "all"}:
        return f"ERROR [E_BAD_ARGUMENT] Invalid state '{state}'. Use open, closed or all."
    count = max(1, min(int(limit), 100))

    def viaRest() -> str:
        data = getRestClient().request(
            "GET", "/repos/{repo}/issues", params={"state": chosen, "per_page": count}
        )
        # The issues endpoint also returns pull requests; drop them.
        issues = [item for item in data if "pull_request" not in item]
        return _formatIssueLike(issues, "issues")

    return _runGithub(["issue", "list", "--state", chosen, "--limit", str(count)], viaRest)


@tool
def githubCreateIssue(title: str, body: str = "", labels: list[str] | None = None) -> str:
    """Create an issue.

    Args:
        title: Issue title.
        body: Issue description in markdown.
        labels: Optional list of label names to apply.
    """
    if not (title or "").strip():
        return "ERROR [E_BAD_ARGUMENT] An issue title is required."

    ghArgs = ["issue", "create", "--title", title, "--body", body or ""]
    for label in labels or []:
        ghArgs += ["--label", label]

    def viaRest() -> str:
        payload: dict[str, Any] = {"title": title, "body": body or ""}
        if labels:
            payload["labels"] = labels
        data = getRestClient().request("POST", "/repos/{repo}/issues", json=payload)
        return f"Created issue #{data['number']}: {data['title']}\n{data['html_url']}"

    return _runGithub(ghArgs, viaRest)


@tool
def githubCommentOnIssue(number: int, body: str) -> str:
    """Add a comment to an issue or pull request.

    Args:
        number: The issue or pull request number.
        body: The comment text.
    """
    if not (body or "").strip():
        return "ERROR [E_BAD_ARGUMENT] A comment body is required."
    try:
        issueNumber = _asInt(number, "issue number")
    except GitChatError as exc:
        return f"ERROR {exc}"

    def viaRest() -> str:
        data = getRestClient().request(
            "POST", f"/repos/{{repo}}/issues/{issueNumber}/comments", json={"body": body}
        )
        return f"Comment added to #{issueNumber}: {data.get('html_url')}"

    return _runGithub(["issue", "comment", str(issueNumber), "--body", body], viaRest)


@tool
def githubCloseIssue(number: int, reason: str = "completed") -> str:
    """Close an issue.

    Args:
        number: The issue number.
        reason: Either "completed" or "not_planned".
    """
    chosen = (reason or "completed").lower()
    if chosen not in {"completed", "not_planned"}:
        return f"ERROR [E_BAD_ARGUMENT] Invalid reason '{reason}'."
    try:
        issueNumber = _asInt(number, "issue number")
    except GitChatError as exc:
        return f"ERROR {exc}"

    def viaRest() -> str:
        getRestClient().request(
            "PATCH", f"/repos/{{repo}}/issues/{issueNumber}",
            json={"state": "closed", "state_reason": chosen},
        )
        return f"Closed issue #{issueNumber} as {chosen}."

    return _runGithub(["issue", "close", str(issueNumber), "--reason", chosen], viaRest)


@tool
def githubListWorkflowRuns(limit: int = 10) -> str:
    """List recent GitHub Actions workflow runs and their conclusions.

    Args:
        limit: Maximum number of runs to return.
    """
    count = max(1, min(int(limit), 50))

    def viaRest() -> str:
        data = getRestClient().request(
            "GET", "/repos/{repo}/actions/runs", params={"per_page": count}
        )
        runs = data.get("workflow_runs", [])
        if not runs:
            return "No workflow runs found."
        lines = [
            f"{run['name']} | {run['status']}/{run.get('conclusion') or 'pending'} "
            f"| {run['head_branch']} | {run['created_at']}"
            for run in runs
        ]
        return f"{len(runs)} workflow runs:\n" + "\n".join(lines)

    return _runGithub(["run", "list", "--limit", str(count)], viaRest)


@tool
def githubConnectionCheck() -> str:
    """Verify that this project is connected to GitHub and report which backend will be used."""
    try:
        repository = detectRepository()
    except GitChatError as exc:
        return f"ERROR {exc}"
    backend = "gh CLI" if _ghUsable() else "REST API (GITHUB_TOKEN)"
    return f"Connected to {repository} via {backend}."


GITHUB_TOOLS = [
    githubRepoInfo,
    githubConnectionCheck,
    githubListPullRequests,
    githubViewPullRequest,
    githubCreatePullRequest,
    githubMergePullRequest,
    githubListIssues,
    githubCreateIssue,
    githubCommentOnIssue,
    githubCloseIssue,
    githubListWorkflowRuns,
]

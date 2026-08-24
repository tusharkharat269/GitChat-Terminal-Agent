"""GitHub REST fallback, used when the `gh` CLI is absent or unauthenticated.

Implemented directly on `requests` rather than a heavier SDK: gitChat needs a
dozen endpoints, and this keeps the dependency surface (and the install
failure modes) small.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import requests

from config.settings import getSettings
from core.context import getExecutor
from core.exceptions import GitChatError, ProviderError
from core.logger import getLogger

logger = getLogger("tools.githubClient")

API_ROOT = "https://api.github.com"
REQUEST_TIMEOUT = 30

# Matches both https://github.com/owner/repo(.git) and git@github.com:owner/repo(.git)
REMOTE_PATTERN = re.compile(r"github\.com[:/](?P<owner>[^/]+)/(?P<repo>[^/\s]+?)(?:\.git)?$")


def detectRepository() -> str:
    """Derive "owner/name" from the sandbox's origin remote."""
    result = getExecutor().git(["remote", "get-url", "origin"])
    if not result.ok:
        raise ProviderError(
            "This repository has no 'origin' remote configured",
            code="E_NO_REMOTE",
            details=result.stderr.strip() or "Add a remote with: git remote add origin <url>",
        )

    match = REMOTE_PATTERN.search(result.stdout.strip())
    if not match:
        raise ProviderError(
            "The 'origin' remote does not point at GitHub",
            code="E_NOT_GITHUB",
            details=f"Remote URL: {result.stdout.strip()}",
        )
    return f"{match['owner']}/{match['repo']}"


class GitHubRestClient:
    """Minimal authenticated REST client scoped to one repository."""

    def __init__(self, token: str, repository: str):
        if not token:
            raise ProviderError(
                "GitHub access is unavailable",
                code="E_NO_GITHUB_AUTH",
                details="Install and authenticate the `gh` CLI, or set GITHUB_TOKEN in .env.",
            )
        self.repository = repository
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "gitChat",
            }
        )

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{API_ROOT}{path.format(repo=self.repository)}"
        try:
            response = self._session.request(method, url, timeout=REQUEST_TIMEOUT, **kwargs)
        except requests.RequestException as exc:
            raise ProviderError(
                "Could not reach the GitHub API", code="E_NETWORK", details=str(exc)
            ) from exc

        if response.status_code == 401:
            raise ProviderError(
                "GitHub rejected the credentials", code="E_BAD_TOKEN",
                details="GITHUB_TOKEN is invalid or expired.",
            )
        if response.status_code == 403 and "rate limit" in response.text.lower():
            raise ProviderError(
                "GitHub API rate limit exceeded", code="E_RATE_LIMIT",
                details="Wait for the limit to reset or use an authenticated token with a higher quota.",
            )
        if response.status_code == 404:
            raise ProviderError(
                f"Not found on GitHub: {path.format(repo=self.repository)}",
                code="E_NOT_FOUND",
                details="Check the repository, number, or that the token has access.",
            )
        if not response.ok:
            detail = ""
            try:
                payload = response.json()
                detail = payload.get("message", "")
                if payload.get("errors"):
                    detail += f" | {payload['errors']}"
            except ValueError:
                detail = response.text[:300]
            raise ProviderError(
                f"GitHub API returned {response.status_code}", code="E_API_ERROR", details=detail
            )

        if response.status_code == 204 or not response.content:
            return {}
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderError(
                "GitHub returned a malformed response", code="E_BAD_RESPONSE", details=str(exc)
            ) from exc


@lru_cache(maxsize=8)
def _clientFor(repository: str, token: str) -> GitHubRestClient:
    return GitHubRestClient(token=token, repository=repository)


def getRestClient() -> GitHubRestClient:
    settings = getSettings()
    token = settings.githubToken or _tokenFromGhCli()
    return _clientFor(detectRepository(), token)


def _tokenFromGhCli() -> str:
    """Borrow the `gh` CLI's token when it is installed but we still use REST."""
    try:
        result = getExecutor().gh(["auth", "token"], timeout=15)
        return result.stdout.strip() if result.ok else ""
    except GitChatError:
        return ""

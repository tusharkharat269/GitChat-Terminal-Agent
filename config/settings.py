"""Central configuration, loaded from environment / .env with sane defaults."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    openaiApiKey: str = Field(default="", validation_alias=AliasChoices("OPENAI_API_KEY"))
    anthropicApiKey: str = Field(default="", validation_alias=AliasChoices("ANTHROPIC_API_KEY"))
    githubToken: str = Field(default="", validation_alias=AliasChoices("GITHUB_TOKEN"))

    llmProvider: Literal["openai", "anthropic"] = Field(
        default="openai", validation_alias=AliasChoices("GITCHAT_LLM_PROVIDER")
    )
    openaiModel: str = Field(default="gpt-4o", validation_alias=AliasChoices("GITCHAT_OPENAI_MODEL"))
    anthropicModel: str = Field(
        default="claude-sonnet-4-20250514", validation_alias=AliasChoices("GITCHAT_ANTHROPIC_MODEL")
    )
    temperature: float = Field(default=0.0, validation_alias=AliasChoices("GITCHAT_TEMPERATURE"))

    projectsDirName: str = Field(default="projects", validation_alias=AliasChoices("GITCHAT_PROJECTS_DIR"))
    commandTimeout: int = Field(default=120, validation_alias=AliasChoices("GITCHAT_COMMAND_TIMEOUT"))
    maxIterations: int = Field(default=12, validation_alias=AliasChoices("GITCHAT_MAX_ITERATIONS"))
    maxOutputChars: int = Field(default=6000, validation_alias=AliasChoices("GITCHAT_MAX_OUTPUT_CHARS"))
    memoryTopK: int = Field(default=4, validation_alias=AliasChoices("GITCHAT_MEMORY_TOP_K"))
    recentTurns: int = Field(default=6, validation_alias=AliasChoices("GITCHAT_RECENT_TURNS"))
    logLevel: str = Field(default="INFO", validation_alias=AliasChoices("GITCHAT_LOG_LEVEL"))

    @property
    def baseDir(self) -> Path:
        return BASE_DIR

    @property
    def projectsDir(self) -> Path:
        path = Path(self.projectsDirName)
        return path if path.is_absolute() else BASE_DIR / path

    @property
    def dataDir(self) -> Path:
        return BASE_DIR / "data"

    @property
    def logsDir(self) -> Path:
        return BASE_DIR / "logs"

    @property
    def activeModel(self) -> str:
        return self.openaiModel if self.llmProvider == "openai" else self.anthropicModel

    def hasKeyFor(self, provider: str) -> bool:
        return bool(self.openaiApiKey if provider == "openai" else self.anthropicApiKey)

    def availableProviders(self) -> list[str]:
        return [p for p in ("openai", "anthropic") if self.hasKeyFor(p)]

    def ensureDirs(self) -> None:
        for directory in (self.projectsDir, self.dataDir, self.logsDir):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def getSettings() -> Settings:
    return Settings()

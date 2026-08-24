"""Embedding backends.

OpenAI embeddings are used when a key is present; otherwise a deterministic
hashing embedder keeps semantic recall working offline (and for Anthropic-only
setups) without adding a local model dependency.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

from config.settings import getSettings
from core.logger import getLogger

logger = getLogger("memory.embeddings")

TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")


class Embedder(Protocol):
    dimension: int
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-10)


class HashingEmbedder:
    """Hashed bag of unigrams and bigrams with sublinear term weighting.

    Not as sharp as a learned model, but it is dependency-free, deterministic
    and good enough to surface "what did I do to that branch earlier" recall.
    """

    name = "hashing-v1"

    def __init__(self, dimension: int = 512):
        self.dimension = dimension

    def _bucket(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dimension

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = TOKEN_PATTERN.findall((text or "").lower())
            grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
            for gram in grams:
                matrix[row, self._bucket(gram)] += 1.0
            np.log1p(matrix[row], out=matrix[row])
        return _normalize(matrix)


class OpenAIEmbedder:
    """Wraps OpenAI embeddings, degrading to hashing if a request fails."""

    name = "openai-text-embedding-3-small"
    dimension = 1536

    def __init__(self, apiKey: str):
        from langchain_openai import OpenAIEmbeddings

        self._client = OpenAIEmbeddings(model="text-embedding-3-small", api_key=apiKey)
        self._fallback = HashingEmbedder(dimension=self.dimension)

    def embed(self, texts: list[str]) -> np.ndarray:
        try:
            vectors = self._client.embed_documents(texts)
            return _normalize(np.asarray(vectors, dtype=np.float32))
        except Exception as exc:  # network/quota issues must not break the chat loop
            logger.warning("OpenAI embedding failed, using hashing fallback: %s", exc)
            return self._fallback.embed(texts)


def getEmbedder() -> Embedder:
    settings = getSettings()
    if settings.openaiApiKey:
        logger.info("Using OpenAI embeddings")
        return OpenAIEmbedder(settings.openaiApiKey)
    logger.info("No OpenAI key; using local hashing embeddings")
    return HashingEmbedder()

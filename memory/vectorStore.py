"""Persistent local vector store, one collection per project.

Stored as a numpy matrix plus a JSON sidecar under data/vectordb/<slug>/, so
history survives restarts with no database server and no native dependencies.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from core.logger import getLogger
from memory.embeddings import Embedder, getEmbedder

logger = getLogger("memory.vectorStore")


@dataclass
class MemoryRecord:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)
    createdAt: str = ""

    def toDict(self) -> dict:
        return {"id": self.id, "text": self.text, "metadata": self.metadata, "createdAt": self.createdAt}

    @classmethod
    def fromDict(cls, data: dict) -> "MemoryRecord":
        return cls(
            id=data["id"],
            text=data["text"],
            metadata=data.get("metadata", {}),
            createdAt=data.get("createdAt", ""),
        )


class LocalVectorStore:
    """Cosine-similarity store over an in-memory matrix persisted to disk."""

    def __init__(self, storeDir: Path, embedder: Embedder | None = None):
        self.storeDir = storeDir
        self.storeDir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or getEmbedder()
        self.vectorsPath = storeDir / "vectors.npy"
        self.recordsPath = storeDir / "records.json"
        self.metaPath = storeDir / "meta.json"
        self._vectors: np.ndarray = np.zeros((0, self.embedder.dimension), dtype=np.float32)
        self._records: list[MemoryRecord] = []
        self._load()

    def _load(self) -> None:
        if not (self.vectorsPath.exists() and self.recordsPath.exists()):
            return
        try:
            meta = json.loads(self.metaPath.read_text(encoding="utf-8")) if self.metaPath.exists() else {}
            # A different embedder produces incomparable vectors; start fresh.
            if meta.get("embedder") != self.embedder.name:
                logger.warning(
                    "Embedder changed (%s -> %s); resetting vector store at %s",
                    meta.get("embedder"), self.embedder.name, self.storeDir,
                )
                return

            vectors = np.load(self.vectorsPath)
            records = [MemoryRecord.fromDict(item) for item in json.loads(self.recordsPath.read_text("utf-8"))]
            if vectors.shape[0] != len(records) or vectors.shape[1] != self.embedder.dimension:
                logger.warning("Vector store at %s is inconsistent; resetting", self.storeDir)
                return
            self._vectors, self._records = vectors.astype(np.float32), records
            logger.info("Loaded %d memories from %s", len(records), self.storeDir)
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Could not load vector store at %s: %s", self.storeDir, exc)

    def _writeAtomic(self, path: Path, writer) -> None:
        tempPath = path.with_suffix(path.suffix + ".tmp")
        writer(tempPath)
        os.replace(tempPath, path)

    def _saveVectors(self, path: Path) -> None:
        # Write through a handle: np.save(path) would append a second ".npy".
        with path.open("wb") as handle:
            np.save(handle, self._vectors)

    def persist(self) -> None:
        try:
            self._writeAtomic(self.vectorsPath, self._saveVectors)
            self._writeAtomic(
                self.recordsPath,
                lambda p: p.write_text(
                    json.dumps([r.toDict() for r in self._records], ensure_ascii=False, indent=2), "utf-8"
                ),
            )
            self.metaPath.write_text(
                json.dumps({"embedder": self.embedder.name, "dimension": self.embedder.dimension}), "utf-8"
            )
        except OSError as exc:
            logger.error("Failed to persist vector store at %s: %s", self.storeDir, exc)

    def add(self, text: str, metadata: dict | None = None) -> str | None:
        """Embed and store one memory. Returns its id, or None when skipped."""
        cleaned = (text or "").strip()
        if not cleaned:
            return None
        try:
            vector = self.embedder.embed([cleaned])
        except Exception as exc:  # memory is best-effort; never break the chat loop
            logger.error("Embedding failed, memory not stored: %s", exc)
            return None

        record = MemoryRecord(
            id=str(uuid.uuid4()),
            text=cleaned,
            metadata=metadata or {},
            createdAt=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        self._vectors = np.vstack([self._vectors, vector.astype(np.float32)]) if len(self._records) else vector.astype(np.float32)
        self._records.append(record)
        self.persist()
        return record.id

    def search(self, query: str, topK: int = 4, minScore: float = 0.15) -> list[tuple[MemoryRecord, float]]:
        """Return the most semantically similar memories above a relevance floor."""
        if not self._records or not (query or "").strip():
            return []
        try:
            queryVector = self.embedder.embed([query])[0]
        except Exception as exc:
            logger.error("Embedding failed during search: %s", exc)
            return []

        scores = self._vectors @ queryVector
        ranked = np.argsort(scores)[::-1][: max(1, topK)]
        return [(self._records[i], float(scores[i])) for i in ranked if scores[i] >= minScore]

    def __len__(self) -> int:
        return len(self._records)

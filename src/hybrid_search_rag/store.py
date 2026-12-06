"""Local JSONL chunk store: the single chunk set both retrievers are built from."""

import json
from pathlib import Path

from .models import Chunk


class ChunkStore:
    def __init__(self, path: Path):
        self.path = path
        self._chunks: dict[str, Chunk] = {}
        self.reload()

    def reload(self) -> None:
        self._chunks = {}
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    chunk = Chunk(**json.loads(line))
                    self._chunks[chunk.id] = chunk

    def replace_all(self, chunks: list[Chunk]) -> None:
        """Write the full chunk set atomically, then reload it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for chunk in chunks:
                fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        tmp.replace(self.path)
        self.reload()

    def get(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    def all(self) -> list[Chunk]:
        return list(self._chunks.values())

    def ids(self) -> set[str]:
        return set(self._chunks)

    def __len__(self) -> int:
        return len(self._chunks)

"""Cache des embeddings de prompt : en mémoire (LRU) et sur disque (safetensors)."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path


def cache_key(**parts) -> str:
    """Clé stable : hachage des paramètres qui déterminent l'embedding."""
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class EmbeddingCache:
    def __init__(self, directory: Path | None, max_memory_items: int = 64):
        self.directory = directory
        self.max_items = max_memory_items
        self._memory: OrderedDict[str, object] = OrderedDict()

    def _path(self, key: str) -> Path:
        assert self.directory is not None
        return self.directory / key[:2] / f"{key}.safetensors"

    def get(self, key: str):
        """Renvoie le tenseur (sur CPU) ou None."""
        if key in self._memory:
            self._memory.move_to_end(key)
            return self._memory[key]
        if self.directory is not None and self._path(key).is_file():
            from safetensors.torch import load_file

            tensor = load_file(self._path(key))["embeds"]
            self._remember(key, tensor)
            return tensor
        return None

    def put(self, key: str, tensor) -> None:
        tensor = tensor.detach().to("cpu").contiguous()
        self._remember(key, tensor)
        if self.directory is not None:
            from safetensors.torch import save_file

            path = self._path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_file({"embeds": tensor}, path)

    def _remember(self, key: str, tensor) -> None:
        self._memory[key] = tensor
        self._memory.move_to_end(key)
        while len(self._memory) > self.max_items:
            self._memory.popitem(last=False)

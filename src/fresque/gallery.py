"""Galerie des images produites : liste, paramètres de génération, recherche.

Les paramètres (prompt, modèle, graine, taille, références…) sont lus dans les
métadonnées PNG que le worker écrit dans chaque image (`fresque`), puis gardés en
mémoire tant que le fichier ne change pas.

Ce module ne dépend pas de PyTorch.
"""

from __future__ import annotations

import json
from pathlib import Path


class Gallery:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._cache: dict[str, tuple[float, dict | None]] = {}

    def params(self, path: Path) -> dict | None:
        """Paramètres de génération d'une image (None si absents ou illisibles)."""
        from PIL import Image

        key = str(path)
        mtime = path.stat().st_mtime
        cached = self._cache.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
        try:
            with Image.open(path) as img:
                raw = img.info.get("fresque")
            params = json.loads(raw) if raw else None
        except (OSError, ValueError):
            params = None
        self._cache[key] = (mtime, params)
        return params

    def list(self, limit: int = 24, offset: int = 0, query: str = "") -> tuple[list[dict], int]:
        """Images les plus récentes d'abord ; `query` cherche dans le prompt et le nom.
        Renvoie (page, nombre total d'images correspondantes)."""
        if not self.root.is_dir():
            return [], 0
        files = sorted(self.root.glob("**/*.png"), key=lambda p: p.stat().st_mtime,
                       reverse=True)
        words = query.lower().split()
        items = []
        for path in files:
            rel = path.relative_to(self.root).as_posix()
            params = self.params(path)
            if words:
                p = params or {}
                haystack = f"{rel} {p.get('prompt', '')} {p.get('enhanced_prompt') or ''}".lower()
                if not all(w in haystack for w in words):
                    continue
            items.append({"path": rel, "url": f"/outputs/{rel}",
                          "modified": path.stat().st_mtime, "params": params})
        return items[offset: offset + limit], len(items)

"""Images envoyées par l'utilisateur (références pour l'édition), stockées dans un
dossier (`inputs/` par défaut), comme le dossier `input` de ComfyUI.

Chaque image reçoit un identifiant lisible et stable : `<nom d'origine>_<empreinte>.<ext>`.
Envoyer deux fois la même image donne le même identifiant (pas de doublon). Le
contenu est vérifié (vraie image, taille raisonnable) avant d'être enregistré.

Ce module ne dépend pas de PyTorch.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

MAX_BYTES = 50 * 2**20
MAX_PIXELS = 40_000_000  # garde-fou contre les images démesurées (« bombes »)
FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
_ID = re.compile(r"^[\w\-]{1,60}_[0-9a-f]{12}\.(png|jpg|webp)$")


class UploadError(ValueError):
    pass


def _clean_stem(filename: str) -> str:
    stem = Path(filename or "image").stem
    stem = re.sub(r"[^\w\-]+", "-", stem, flags=re.UNICODE).strip("-_")
    return (stem or "image")[:40]


TEMPORARY = ".tmp"  # sous-dossier des images intermédiaires d'un workflow


class UploadStore:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        # Images intermédiaires d'exécutions précédentes (application arrêtée avant la
        # fin) : plus aucune ne s'en sert.
        tmp = self.directory / TEMPORARY
        if tmp.is_dir():
            for p in tmp.iterdir():
                p.unlink(missing_ok=True)

    def save(self, data: bytes, filename: str = "image", temporary: bool = False) -> dict:
        """Enregistre l'image ; `temporary` : image intermédiaire d'un workflow (passe
        précédente), hors de la liste des images envoyées, supprimée par `delete`."""
        from PIL import Image

        if not data:
            raise UploadError("fichier vide")
        if len(data) > MAX_BYTES:
            raise UploadError(f"fichier trop gros (maximum {MAX_BYTES // 2**20} Mo)")
        try:
            with Image.open(io.BytesIO(data)) as img:
                fmt = img.format
                width, height = img.size
                if width * height > MAX_PIXELS:
                    raise UploadError("image trop grande")
                img.verify()  # détecte les fichiers tronqués ou corrompus
        except UploadError:
            raise
        except Exception as exc:
            raise UploadError(f"ce n'est pas une image lisible ({exc})") from None
        if fmt not in FORMATS:
            raise UploadError(f"format non pris en charge : {fmt} (PNG, JPEG, WebP)")
        digest = hashlib.sha256(data).hexdigest()[:12]
        image_id = f"{_clean_stem(filename)}_{digest}{FORMATS[fmt]}"
        directory = self.directory / TEMPORARY if temporary else self.directory
        if temporary and (self.directory / image_id).is_file():
            temporary, directory = False, self.directory  # déjà envoyée : on la garde
        path = directory / image_id
        if not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        return {"id": image_id, "width": width, "height": height, "temporary": temporary}

    def path(self, image_id: str) -> Path:
        if not _ID.match(image_id or ""):
            raise UploadError(f"identifiant d'image invalide : {image_id}")
        for path in (self.directory / image_id, self.directory / TEMPORARY / image_id):
            if path.is_file():
                return path
        raise FileNotFoundError(image_id)

    def delete_temporary(self, image_id: str) -> None:
        """Supprime une image intermédiaire (sans effet sur les images envoyées)."""
        if _ID.match(image_id or ""):
            (self.directory / TEMPORARY / image_id).unlink(missing_ok=True)

    def size(self, image_id: str) -> tuple[int, int]:
        from PIL import Image

        with Image.open(self.path(image_id)) as img:
            return img.size

    def list(self, limit: int = 200) -> list[dict]:
        if not self.directory.is_dir():
            return []
        files = sorted((p for p in self.directory.iterdir() if _ID.match(p.name)),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        return [{"id": p.name, "modified": p.stat().st_mtime} for p in files[:limit]]

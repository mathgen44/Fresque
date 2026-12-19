"""Projet d'entraînement : images d'un dossier, sélection, descriptions, seaux de taille.

Un projet vit dans `training/<nom>/` :

  - `project.json` : dossier des images, mot déclencheur, réglages, et pour chaque
    image sa sélection et sa description ;
  - `cache/` : latents et embeddings calculés une fois avant l'entraînement ;
  - `samples/`, `checkpoints/`, `status.json`, `train.log` : suivi de l'entraînement.

Les images restent dans le dossier de l'utilisateur ; une description déjà présente à
côté d'une image (`photo.txt`, convention de kohya et d'ai-toolkit) est reprise à la
première lecture.

Redimensionnement : chaque image va dans le seau (largeur × hauteur, multiples de 16)
dont le rapport d'aspect est le plus proche du sien, d'une surface proche de
`résolution²` ; elle est mise à l'échelle pour couvrir le seau puis rognée au centre.

Ce module ne dépend que de Pillow (pas de PyTorch).
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
GRID = 16  # côtés multiples de 16 : demandé par FLUX 3 (VAE ÷ 8, jetons 2 × 2)
MAX_ASPECT = 2.5  # rapports plus allongés : rognés jusqu'à 2,5:1
RESOLUTIONS = (512, 768, 1024)
CAPTION_MODES = ("detail", "subject")
PROJECT_FILE = "project.json"


@dataclass
class Settings:
    """Réglages d'un entraînement. Les défauts conviennent à une carte de 16 Go."""

    resolution: int = 768
    steps: int = 1500
    rank: int = 32
    learning_rate: float = 1e-4
    sample_every: int = 250  # 0 : pas d'échantillon pendant l'entraînement
    save_every: int = 250  # sauvegarde de reprise
    seed: int = 0
    caption_dropout: float = 0.05  # part des pas sans description (garde le guidage)
    sample_prompts: list[str] = field(default_factory=list)  # vide : 2 descriptions du jeu
    sample_steps: int = 20
    gradient_checkpointing: bool = True

    @classmethod
    def from_dict(cls, raw: dict | None) -> Settings:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in (raw or {}).items() if k in known})


# Préréglages proposés à l'écran (les autres réglages gardent leurs défauts).
PRESETS = {
    "rapide": {"resolution": 512, "steps": 1000, "rank": 16},
    "equilibre": {"resolution": 768, "steps": 1500, "rank": 32},
    "qualite": {"resolution": 1024, "steps": 2000, "rank": 32},
}


@dataclass
class ImageItem:
    file: str  # nom relatif au dossier des images
    include: bool = True
    caption: str = ""
    width: int = 0
    height: int = 0


@dataclass
class Project:
    name: str
    folder: str
    trigger: str = ""
    # « subject » (défaut) : personnage ou objet, dont l'apparence n'est pas décrite mais
    # portée par le mot déclencheur (sans déclencheur : descriptions complètes) ;
    # « detail » : description complète (style, ambiance).
    caption_mode: str = "subject"
    images: list[ImageItem] = field(default_factory=list)
    settings: Settings = field(default_factory=Settings)
    created: float = field(default_factory=time.time)
    # Machine où entraîner (vide : celle de l'application) et, pour des images venues
    # d'un dossier d'une autre machine, ce dossier : {"host": …, "path": …}.
    machine: str = ""
    source: dict | None = None

    # --- Fichiers --------------------------------------------------------------

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> Project:
        return cls(name=raw["name"], folder=raw["folder"], trigger=raw.get("trigger", ""),
                   caption_mode=raw.get("caption_mode", "subject"),
                   images=[ImageItem(**i) for i in raw.get("images", [])],
                   settings=Settings.from_dict(raw.get("settings")),
                   created=raw.get("created", time.time()),
                   machine=raw.get("machine", ""), source=raw.get("source"))

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / PROJECT_FILE
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1),
                       encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, directory: Path) -> Project:
        return cls.from_dict(json.loads((directory / PROJECT_FILE).read_text(encoding="utf-8")))

    # --- Images ----------------------------------------------------------------

    def path_of(self, item: ImageItem) -> Path:
        return Path(self.folder) / item.file

    def selected(self) -> list[ImageItem]:
        return [i for i in self.images if i.include]

    def rescan(self) -> tuple[int, int]:
        """Relit le dossier : ajoute les nouvelles images, retire celles disparues.
        Renvoie (ajoutées, retirées)."""
        found = list_images(Path(self.folder))
        known = {i.file: i for i in self.images}
        names = [p.relative_to(self.folder).as_posix() for p in found]
        added = 0
        images = []
        for name, path in zip(names, found, strict=True):
            item = known.get(name)
            if item is None:
                width, height = image_size(path)
                item = ImageItem(name, caption=sidecar_caption(path), width=width,
                                 height=height)
                added += 1
            images.append(item)
        removed = len(set(known) - set(names))
        self.images = images
        return added, removed

    def caption_for_training(self, item: ImageItem) -> str:
        """Description donnée au modèle : le mot déclencheur en tête s'il en manque."""
        return with_trigger(item.caption, self.trigger)


def slug(name: str) -> str:
    """Nom de projet utilisable comme dossier et nom de fichier."""
    s = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.UNICODE).strip("_")
    if not s:
        raise ValueError("nom de projet vide")
    return s[:64]


def with_trigger(caption: str, trigger: str) -> str:
    caption, trigger = caption.strip(), trigger.strip()
    if not trigger or re.search(rf"(?<!\w){re.escape(trigger)}(?!\w)", caption,
                                flags=re.IGNORECASE):
        return caption
    return f"{trigger}, {caption}" if caption else trigger


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise ValueError(f"dossier introuvable : {folder}")
    return sorted((p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
                   and p.is_file()), key=lambda p: p.relative_to(folder).as_posix().lower())


def sidecar_caption(path: Path) -> str:
    txt = path.with_suffix(".txt")
    try:
        return txt.read_text(encoding="utf-8").strip() if txt.is_file() else ""
    except (OSError, UnicodeDecodeError):
        return ""


def image_size(path: Path) -> tuple[int, int]:
    """Taille affichée (après rotation EXIF), sans décoder l'image."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            w, h = im.size
            orientation = im.getexif().get(0x0112, 1)
    except OSError:
        return 0, 0
    return (h, w) if orientation in (5, 6, 7, 8) else (w, h)


# --- Seaux de taille ----------------------------------------------------------------


def buckets(resolution: int) -> list[tuple[int, int]]:
    """Tailles (largeur, hauteur) multiples de 16, de surface ≤ résolution², du
    portrait 1:2,5 au paysage 2,5:1."""
    area = resolution * resolution
    out = set()
    w = GRID * math.ceil(resolution / MAX_ASPECT ** 0.5 / GRID)
    while True:
        h = GRID * int(area / w // GRID)
        if h < w / MAX_ASPECT - GRID:
            break
        if h <= w * MAX_ASPECT + GRID and h >= GRID:
            out.add((w, h))
            out.add((h, w))
        w += GRID
    return sorted(out)


def bucket_for(width: int, height: int, resolution: int) -> tuple[int, int]:
    """Seau au rapport d'aspect le plus proche ; à égalité, la plus grande surface."""
    ratio = math.log(width / height)
    return min(buckets(resolution),
               key=lambda b: (round(abs(math.log(b[0] / b[1]) - ratio), 6), -b[0] * b[1]))


def prepare_image(path: Path, resolution: int):
    """Image RGB à la taille de son seau (mise à l'échelle LANCZOS, rognage centré) ;
    renvoie (image, agrandie) où `agrandie` signale une image trop petite."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
        im = im.convert("RGB")
    bw, bh = bucket_for(im.width, im.height, resolution)
    scale = max(bw / im.width, bh / im.height)
    upscaled = scale > 1.0
    size = (max(bw, round(im.width * scale)), max(bh, round(im.height * scale)))
    im = im.resize(size, Image.Resampling.LANCZOS)
    left, top = (im.width - bw) // 2, (im.height - bh) // 2
    return im.crop((left, top, left + bw, top + bh)), upscaled


def project_dir(root: Path, name: str) -> Path:
    return Path(root) / slug(name)


def open_project(root: Path, name: str, folder: str | Path | None = None) -> tuple[Path, Project]:
    """Projet `name` (créé s'il n'existe pas : `folder` est alors obligatoire) ; un
    nouveau `folder` remplace l'ancien. Le dossier des images est relu."""
    directory = project_dir(root, name)
    if (directory / PROJECT_FILE).is_file():
        project = Project.load(directory)
        if folder is not None and Path(folder).resolve() != Path(project.folder).resolve():
            project.folder = str(Path(folder).resolve())
    elif folder is None:
        raise ValueError(f"projet inconnu : {name} (donner le dossier des images)")
    else:
        project = Project(name=name.strip(), folder=str(Path(folder).resolve()))
    project.rescan()
    project.save(directory)
    return directory, project

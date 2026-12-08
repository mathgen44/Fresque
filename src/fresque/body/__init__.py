"""Morphologie : le corps d'une personne (forme et proportions, estimées en 3D d'après sa
photo) placé dans une autre pose, rendu en carte de profondeur pour les LoRA
« refcontrol ».

- `sam3d.py` : SAM 3D Body (Meta, SAM License — voir LICENSE-SAM.txt), corps seul ;
- `mhr.py` : rig MHR (Meta, licence Apache 2.0), en PyTorch pur ;
- `fit.py` : ajustement de la forme sur la silhouette détourée ;
- `render.py` : rendu de la carte de profondeur.

Le checkpoint de SAM 3D Body (`sam-3d-body-dinov3.ckpt`, accès sur demande auprès de
Meta) n'est pas téléchargé par Fresque : le placer dans `models/body/` (ou dans le
dossier `detection/` d'un dossier de modèles supplémentaire, comme celui de ComfyUI).
Les fichiers de MHR (~25 Mo) sont téléchargés au premier usage.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger("fresque.body")

CHECKPOINT_NAMES = ("sam-3d-body-dinov3.ckpt", "sam_3d_body_dinov3.ckpt", "model.ckpt")
SUBDIRS = ("body", "detection", "sam3d", "sam-3d-body")


def find_checkpoint(models: Path, extra: list[Path] = ()) -> Path | None:
    """Checkpoint officiel de SAM 3D Body dans les dossiers de modèles."""
    for root in (models, *extra):
        for sub in SUBDIRS:
            for name in CHECKPOINT_NAMES:
                p = Path(root) / sub / name
                if p.is_file():
                    return p
    return None


@dataclass
class Body:
    """Corps estimé sur une photo : forme, proportions, pose et caméra (tenseurs 1 × n),
    taille de l'image."""

    shape: object
    scale: object
    global_rot: object
    body_pose: object
    hand: object
    cam_t: object
    focal: float
    size: tuple[int, int]
    vertices: object  # maillage estimé, repère caméra, sans la translation


class BodyEstimator:
    """SAM 3D Body + rig MHR, sur le GPU s'il a la place, sinon sur le CPU."""

    def __init__(self, checkpoint: Path, models: Path, device: str | None = None,
                 remover=None):
        """`remover` : BiRefNet déjà chargé (partagé avec le détourage), sinon créé ici."""
        import torch

        from fresque.background import BackgroundRemover

        from . import sam3d

        if device is None:
            device = "cpu"
            if torch.cuda.is_available():
                free, _ = torch.cuda.mem_get_info()
                device = "cuda" if free > 3.5 * 2**30 else "cpu"
        self.device = device
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = sam3d.load(Path(checkpoint), Path(models) / "body" / "mhr", device,
                                backbone_dtype=dtype)
        self.remover = remover or BackgroundRemover(Path(models) / "background")
        self._lock = threading.Lock()
        self._cache: dict[tuple, Body] = {}
        log.info("SAM 3D Body chargé (%s)", device)

    def silhouette(self, image) -> np.ndarray:
        """Silhouette de la personne (H × W, 0/1) par la suppression d'arrière-plan."""
        from PIL import Image

        a = self.remover.mask(image)
        m = Image.fromarray((a * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
        return (np.asarray(m) > 127).astype(np.uint8)

    def estimate(self, image, *, fit: float = 1.0, key: str | None = None) -> Body:
        """Corps de la personne de `image` (PIL) ; `fit` : force de l'ajustement sur la
        silhouette (0 : estimation seule)."""
        from . import fit as fitting

        ck = (key, fit) if key else None
        if ck in self._cache:
            return self._cache[ck]
        img = np.asarray(image.convert("RGB"))
        mask = self.silhouette(image)
        ys, xs = np.nonzero(mask)
        if len(xs) < 100:
            raise ValueError("aucune personne détectée sur la photo")
        box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        with self._lock:
            out = self.model.predict(img, box)
            shape, scale = out["shape"], out["scale"]
            if fit > 0:
                shape, scale = fitting.silhouette_fit(self.model, out, mask, strength=fit)
        body = Body(shape, scale, out["global_rot"], out["body_pose"], out["hand"],
                    out["cam_t"], float(out["focal"]), image.size, out["vertices"])
        if ck:
            if len(self._cache) > 32:
                self._cache.clear()
            self._cache[ck] = body
        return body

    def depth_map(self, person: Body, pose: Body, size: tuple[int, int] | None = None):
        """Corps de `person` dans la pose (et sous la caméra) de `pose`, rendu en carte
        de profondeur RGB de la taille de l'image de la pose, puis cadré sur `size`."""
        import torch
        from PIL import Image

        from . import render

        head = self.model.head_pose
        with self._lock, torch.no_grad():
            params = head.model_params(pose.global_rot, pose.body_pose, pose.hand,
                                       person.scale)
            v, _ = head.mesh(person.shape, params)
            v = v[0] * v.new_tensor([1, -1, -1])
            # Pieds au niveau de ceux de la pose : un corps plus grand ne s'enfonce pas.
            v[:, 1] += pose.vertices[0][:, 1].max() - v[:, 1].max()
            w, h = pose.size
            depth = render.rasterize(v + pose.cam_t[0], head.mhr[0].faces, pose.focal,
                                     (w / 2, h / 2), w, h)
        image = Image.fromarray(render.depth_image(depth)).convert("RGB")
        if size and tuple(size) != image.size:
            image = fit_frame(image, size)
        return image


def fit_frame(image, size):
    """Image cadrée sur `size` : mise à l'échelle sans déformation, bandes noires."""
    from PIL import Image

    w, h = size
    s = min(w / image.width, h / image.height)
    scaled = image.resize((max(1, round(image.width * s)), max(1, round(image.height * s))),
                          Image.BILINEAR)
    out = Image.new("RGB", (w, h))
    out.paste(scaled, ((w - scaled.width) // 2, (h - scaled.height) // 2))
    return out

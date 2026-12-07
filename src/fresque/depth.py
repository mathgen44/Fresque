"""Cartes de profondeur et de normales d'une image (Depth Anything V2 small, CPU).

Elles guident les LoRA « refcontrol » (profondeur ou normales en image 1, la personne en
image 2, mot-clé `refcontrol`) : la silhouette, la pose et le volume de la carte sont
suivis, l'identité vient de la photo.

Modèle : Depth Anything V2 small (licence Apache 2.0), export ONNX
d'onnx-community, exécuté par onnxruntime. Téléchargé au premier usage dans
`models/depth/` et vérifié par son empreinte SHA-256.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path

log = logging.getLogger("fresque.depth")

MODEL = (
    "depth_anything_v2_small.onnx",
    "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/"
    "model.onnx",
    "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
)
INPUT_SIDE = 518  # côté de référence du modèle (multiple de 14)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def ensure_model(directory: Path) -> Path:
    import httpx

    name, url, digest = MODEL
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if not path.is_file():
        log.info("téléchargement de %s", name)
        tmp = path.with_suffix(".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        h = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if h != digest:
            tmp.unlink()
            raise RuntimeError(f"{name} : empreinte inattendue, fichier rejeté")
        tmp.replace(path)
    return path


def normals_from_depth(depth, strength: float = 24.0):
    """Carte de normales (RGB 0..255) d'une profondeur relative (proche = grand) :
    x → rouge, y (vers le haut) → vert, z (vers l'objectif) → bleu ; une surface face à
    l'objectif est lavande (128, 128, 255)."""
    import cv2
    import numpy as np

    d = depth.astype(np.float32)
    d = (d - d.min()) / max(1e-6, float(d.max() - d.min()))
    d = cv2.GaussianBlur(d, (0, 0), 1.0)
    scale = strength * max(d.shape) / 512
    dx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3) * scale
    dy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3) * scale
    # Proche = grand : la surface monte vers l'objectif dans le sens du gradient.
    n = np.dstack([-dx, dy, np.ones_like(d)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return ((n + 1) * 127.5).clip(0, 255).astype(np.uint8)


class DepthEstimator:
    def __init__(self, directory: Path):
        import onnxruntime as ort

        path = ensure_model(Path(directory))
        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._lock = threading.Lock()

    def depth(self, image):
        """Profondeur relative (tableau float, taille de l'image ; proche = grand)."""
        import cv2
        import numpy as np

        rgb = np.asarray(image.convert("RGB"), np.float32) / 255.0
        h, w = rgb.shape[:2]
        k = INPUT_SIDE / min(h, w)  # petit côté à 518, proportions gardées
        nh, nw = max(14, round(h * k / 14) * 14), max(14, round(w * k / 14) * 14)
        x = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        with self._lock:
            out = self._session.run(None, {"pixel_values": x})[0][0]
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)

    def render(self, image, kind: str = "depth"):
        """Image PIL : profondeur en niveaux de gris (proche = clair) ou normales."""
        import numpy as np
        from PIL import Image

        d = self.depth(image)
        if kind == "normal":
            return Image.fromarray(normals_from_depth(d))
        g = (d - d.min()) / max(1e-6, float(d.max() - d.min()))
        return Image.fromarray((g * 255).round().astype(np.uint8)).convert("RGB")

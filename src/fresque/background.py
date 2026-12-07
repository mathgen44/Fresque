"""Suppression de l'arrière-plan : BiRefNet lite (licence MIT), sur le processeur.

Modèle ONNX officiel (publication v1 du dépôt ZhengPeng7/BiRefNet), exécuté par
onnxruntime sans PyTorch ; téléchargé au premier usage dans `models/background/` et
vérifié par son empreinte SHA-256. Le résultat est un PNG RGBA : le sujet garde ses
couleurs, l'arrière-plan devient transparent (avec un contour progressif).
"""

from __future__ import annotations

import io
import logging
import threading
from pathlib import Path

from fresque.faces import _sha256

log = logging.getLogger("fresque.background")

MODEL = (
    "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
    "https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/"
    "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
    "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
)
SIZE = 1024  # entrée du modèle
MEAN = (0.485, 0.456, 0.406)  # normalisation ImageNet
STD = (0.229, 0.224, 0.225)


def ensure_model(directory: Path) -> Path:
    """Chemin du modèle, téléchargé et vérifié s'il manque (~215 Mo)."""
    import httpx

    name, url, digest = MODEL
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if not path.is_file():
        log.info("téléchargement de %s (~215 Mo)", name)
        tmp = path.with_suffix(".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        if _sha256(tmp) != digest:
            tmp.unlink()
            raise RuntimeError(f"{name} : empreinte inattendue, fichier rejeté")
        tmp.replace(path)
    return path


def alpha_to_rgba(image, alpha):
    """Image PIL + masque (tableau 0..1, taille du modèle) → image RGBA."""
    import numpy as np
    from PIL import Image

    mask = Image.fromarray((np.clip(alpha, 0.0, 1.0) * 255).astype(np.uint8), "L")
    mask = mask.resize(image.size, Image.Resampling.BICUBIC)
    out = image.convert("RGB")
    out.putalpha(mask)
    return out


class BackgroundRemover:
    def __init__(self, directory: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(ensure_model(Path(directory))), options, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        self._lock = threading.Lock()

    def mask(self, image):
        """Masque du sujet (tableau SIZE×SIZE, 0 = arrière-plan, 1 = sujet)."""
        import numpy as np

        rgb = image.convert("RGB").resize((SIZE, SIZE), 3)  # bicubique
        x = (np.asarray(rgb, np.float32) / 255.0 - MEAN) / STD
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        with self._lock:
            (out,) = self._session.run(None, {self._input: x})
        alpha = out[0, 0]
        if alpha.min() < 0.0 or alpha.max() > 1.0:  # logits : sigmoïde
            alpha = 1.0 / (1.0 + np.exp(-alpha))
        return alpha

    def remove(self, data: bytes) -> bytes:
        """PNG (ou JPEG…) → PNG RGBA sans arrière-plan, métadonnées « fresque » gardées."""
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo

        image = Image.open(io.BytesIO(data))
        image.load()
        info = image.info.get("fresque")
        out = alpha_to_rgba(image, self.mask(image))
        meta = PngInfo()
        if info:
            meta.add_text("fresque", info)
        buf = io.BytesIO()
        out.save(buf, format="PNG", pnginfo=meta)
        return buf.getvalue()

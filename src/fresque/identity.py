"""Guidage d'identité pendant le débruitage (sans entraînement, sans recollage).

À chaque étape guidée, le planificateur fournit l'estimation de l'image finale
(x̂₀ = x_t − σ·v). Son visage est repéré (YuNet), seule cette zone est décodée par le
VAE de façon dérivable, alignée sur 5 points, puis décrite par SFace (rejoué en
PyTorch, voir `onnx_torch`). L'écart avec le descripteur du visage de référence donne
un gradient sur x̂₀ ; les latents de l'étape suivante sont légèrement déplacés dans ce
sens (méthodes de type FreeDoM, RectifID). Le transformer n'est jamais dérivé : le coût
se limite au décodage de la zone du visage.

La pose, la tenue, le décor restent ceux de la génération : seule l'identité est tirée
vers la référence.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger("fresque.identity")

# Points du visage aligné 112×112 attendus par SFace (ceux d'OpenCV, alignCrop).
TEMPLATE = ((38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366),
            (41.5493, 92.3655), (70.7299, 92.2041))


@dataclass
class IdentityGuide:
    """`reference` : descripteur SFace (128) du visage de référence ;
    `detect(image PIL)` → visages (cadre + 5 points) ; `recognizer` : SFace PyTorch."""

    reference: object
    detect: object
    recognizer: object
    strength: float = 1.0
    start: float = 0.15  # fraction du débruitage où le guidage commence…
    end: float = 0.8  # … et s'arrête (les dernières étapes affinent seulement)
    iterations: int = 3  # pas de gradient par étape guidée
    last_similarity: float | None = None

    def active(self, index: int, steps: int) -> bool:
        f = index / max(1, steps)
        return self.start <= f < self.end

    def __call__(self, vae, unpack, x0, latents, sigma_next: float, width: int,
                 height: int):
        """Latents de l'étape suivante, déplacés vers l'identité de référence.
        `x0` : estimation empaquetée (1, jetons, 128) ; `unpack(tokens, h, w)` → latents
        du VAE (1, 32, 2h, 2w)."""
        import cv2
        import numpy as np
        import torch

        h, w = height // 16, width // 16
        with torch.no_grad():
            full = vae.decode(unpack(x0[:, : h * w], h, w).to(vae.dtype),
                              return_dict=False)[0]
        image = _to_pil(full)
        faces = self.detect(image)
        if not faces:
            return latents
        face = faces[0]
        # Zone du visage en jetons (16 px), avec une marge pour le champ du décodeur.
        x, y, fw, fh = face[:4]
        side = max(fw, fh) * 1.6
        cx, cy = x + fw / 2, y + fh / 2
        tx0 = int(max(0, (cx - side / 2) // 16))
        ty0 = int(max(0, (cy - side / 2) // 16))
        tx1 = int(min(w, -(-(cx + side / 2) // 16)))
        ty1 = int(min(h, -(-(cy + side / 2) // 16)))
        if tx1 - tx0 < 2 or ty1 - ty0 < 2:
            return latents
        # Alignement sur le modèle SFace : similitude des 5 points (en pixels de la zone).
        pts = np.float32(face[4:14]).reshape(5, 2) - np.float32([tx0 * 16, ty0 * 16])
        m, _ = cv2.estimateAffinePartial2D(pts, np.float32(TEMPLATE))
        if m is None:
            return latents
        zw, zh = (tx1 - tx0) * 16, (ty1 - ty0) * 16
        theta = _affine_grid_theta(m, zw, zh)

        grid_tokens = x0[0, : h * w].reshape(h, w, -1)
        delta = torch.zeros_like(grid_tokens[ty0:ty1, tx0:tx1], dtype=torch.float32)
        rms = grid_tokens[ty0:ty1, tx0:tx1].float().pow(2).mean().sqrt()
        step = 0.02 * self.strength * float(rms)
        vae.requires_grad_(False)
        sim = None
        for _ in range(self.iterations):
            delta.requires_grad_(True)
            with torch.enable_grad():
                zone = (grid_tokens[ty0:ty1, tx0:tx1].float() + delta).to(x0.dtype)
                lat = unpack(zone.reshape(1, -1, zone.shape[-1]), ty1 - ty0, tx1 - tx0)
                pix = vae.decode(lat.to(vae.dtype), return_dict=False)[0].float()
                pix = (pix.clamp(-1, 1) + 1) * 127.5  # RGB 0..255, comme SFace
                grid = torch.nn.functional.affine_grid(
                    theta.to(pix.device), (1, 3, 112, 112), align_corners=False)
                aligned = torch.nn.functional.grid_sample(pix, grid, align_corners=False)
                feat = self.recognizer(aligned)
                ref = self.reference.to(feat.device)
                cos = torch.nn.functional.cosine_similarity(feat, ref[None], dim=1)[0]
                (grad,) = torch.autograd.grad(1 - cos, delta)
            sim = float(cos)
            with torch.no_grad():
                g = grad / (grad.pow(2).mean().sqrt() + 1e-8)
                delta = (delta - step * g).detach()
        self.last_similarity = sim
        # x_{t-1} = (1 − σ)·x̂₀ + σ·ε̂ : déplacer x̂₀ de δ déplace les latents de (1 − σ)·δ.
        out = latents.clone()
        tokens = out[0, : h * w].reshape(h, w, -1)
        tokens[ty0:ty1, tx0:tx1] += ((1 - sigma_next) * delta).to(out.dtype)
        log.info("guidage d'identité : ressemblance estimée %.3f", sim)
        return out


def _to_pil(pixels):
    import numpy as np
    from PIL import Image

    arr = ((pixels[0].float().clamp(-1, 1) + 1) * 127.5).round().byte()
    return Image.fromarray(np.ascontiguousarray(arr.permute(1, 2, 0).cpu().numpy()))


def _affine_grid_theta(m, width: int, height: int):
    """Matrice `affine_grid` (coordonnées normalisées) qui échantillonne la zone
    (width × height) pour produire le visage aligné 112×112 : inverse de `m`."""
    import numpy as np
    import torch

    full = np.vstack([m, [0, 0, 1]])
    inv = np.linalg.inv(full)  # 112×112 → zone
    # Normalisation : sortie [-1, 1] → pixels 112 ; pixels zone → [-1, 1].
    out_n = np.array([[112 / 2, 0, 112 / 2 - 0.5], [0, 112 / 2, 112 / 2 - 0.5], [0, 0, 1]])
    in_n = np.array([[2 / width, 0, 1 / width - 1], [0, 2 / height, 1 / height - 1],
                     [0, 0, 1]])
    theta = in_n @ inv @ out_n
    return torch.tensor(theta[:2], dtype=torch.float32)[None]


CLOSE_UP_SIZE = 512
CLOSE_UP_MARGIN = 1.8


def close_up(image, face):
    """Gros plan carré du visage (référence supplémentaire du débruitage : le visage
    d'une photo en pied n'y occupe sinon que quelques centaines de pixels)."""
    from PIL import Image

    from fresque.face_detail import crop_box

    x0, y0, side = crop_box(face, image.size, CLOSE_UP_MARGIN)
    return image.crop((x0, y0, x0 + side, y0 + side)).resize(
        (CLOSE_UP_SIZE, CLOSE_UP_SIZE), Image.Resampling.LANCZOS)


def aligned_face(image, face):
    """Visage aligné 112×112 (RGB, tableau) sur les points attendus par SFace."""
    import cv2
    import numpy as np

    m, _ = cv2.estimateAffinePartial2D(np.float32(face[4:14]).reshape(5, 2),
                                       np.float32(TEMPLATE))
    return cv2.warpAffine(np.asarray(image.convert("RGB")), m, (112, 112),
                          flags=cv2.INTER_LINEAR)


def feature(recognizer, image, face, device):
    """Descripteur SFace (128) d'un visage, par le réseau PyTorch."""
    import torch

    arr = aligned_face(image, face)
    x = torch.from_numpy(arr).permute(2, 0, 1)[None].float().to(device)
    with torch.no_grad():
        return recognizer(x)[0]

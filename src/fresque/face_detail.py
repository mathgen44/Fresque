"""Détail du visage : le visage de l'image produite est régénéré en gros plan, puis
recollé à sa place.

1. Le plus grand visage est détecté (YuNet) et découpé avec une marge (cheveux,
   menton), en carré, puis agrandi à la taille de génération.
2. Le modèle régénère ce gros plan en le prenant pour image 1 : même cadrage, pose,
   expression et lumière. Avec un visage de référence (image 2, lui aussi recadré sur
   le visage), il reprend les traits de cette personne.
3. Le résultat est recalé sur le gros plan d'origine (5 points du visage : échelle,
   position et rotation du modèle compensées), ses couleurs moyennes ajustées, puis il est
   recollé avec un masque elliptique limité au visage (les cheveux d'origine restent), au
   bord progressif. La pose de la photo de référence n'intervient pas : son visage
   n'est jamais recollé.

Ce module ne dépend pas de PyTorch : la génération est passée en paramètre.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

log = logging.getLogger("fresque.face_detail")

GEN_SIZE = 768  # côté du gros plan généré
REF_SIZE = 576  # côté du gros plan de la référence
REF_MARGIN = 1.8
MAX_SHIFT = 0.08  # recalage au plus de 8 % du côté (au-delà : suspect, ignoré)


def crop_box(face: tuple[float, ...], size: tuple[int, int],
             margin: float) -> tuple[int, int, int]:
    """Carré (x, y, côté) centré sur le visage, `margin` fois sa plus grande dimension,
    gardé dans l'image (déplacé, puis réduit si l'image est trop petite)."""
    x, y, w, h = face[:4]
    width, height = size
    side = int(round(min(max(w, h) * margin, width, height)))
    cx, cy = x + w / 2, y + h / 2.2  # un peu plus haut : front et cheveux
    x0 = int(round(min(max(cx - side / 2, 0), width - side)))
    y0 = int(round(min(max(cy - side / 2, 0), height - side)))
    return x0, y0, side


def prompt(has_reference: bool, extra: str = "") -> str:
    text = ("The same close-up portrait as image 1: unchanged framing, head position, "
            "pose, expression, gaze, hairstyle, lighting, colors and background. ")
    if has_reference:
        text += ("The face has the exact identity of the person in image 2: same facial "
                 "features, face shape, eyes, nose, mouth and skin texture. ")
    text += "Sharp, natural, highly detailed face, realistic skin texture."
    if extra.strip():
        text += " " + extra.strip()
    return text


def blend_mask(side: int, face: tuple[float, float, float, float] | None = None,
               feather: float = 0.35):
    """Masque elliptique (0..1) : 1 sur le visage, bord progressif. `face` : cadre du
    visage dans le gros plan ; le masque s'y limite (les cheveux d'origine restent)."""
    import cv2
    import numpy as np

    if face is None:
        face = (side * 0.25, side * 0.22, side * 0.5, side * 0.56)
    x, y, w, h = face[:4]
    mask = np.zeros((side, side), np.float32)
    center = (int(x + w / 2), int(y + h * 0.52))
    axes = (max(1, int(w * 0.5)), max(1, int(h * 0.56)))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
    sigma = max(1.0, w * feather / 3)
    k = int(sigma * 6) | 1
    return np.clip(cv2.GaussianBlur(mask, (k, k), sigma), 0.0, 1.0)


def _points(face) -> list[tuple[float, float]] | None:
    if face is None or len(face) < 14:
        return None
    return [(face[i], face[i + 1]) for i in range(4, 14, 2)]


def align(original, generated, src_face=None, dst_face=None):
    """Recale `generated` sur `original` (tableaux RGB de même taille). Avec les points
    du visage dans les deux images : similitude (échelle, rotation, translation), le
    modèle cadrant parfois le visage un peu plus grand ; sinon translation seule
    (corrélation de phase). Renvoie (image recalée, description du recalage)."""
    import cv2
    import numpy as np

    side = original.shape[0]
    src, dst = _points(src_face), _points(dst_face)
    if src and dst:
        m, _ = cv2.estimateAffinePartial2D(np.float32(src), np.float32(dst))
        if m is not None:
            scale = float(np.hypot(m[0, 0], m[1, 0]))
            if 0.6 < scale < 1.6:
                moved = cv2.warpAffine(generated, m, (side, side), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REFLECT)
                return moved, f"échelle {scale:.2f}, décalage {m[0, 2]:.0f}, {m[1, 2]:.0f}"
    a = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor(generated, cv2.COLOR_RGB2GRAY).astype(np.float32)
    window = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(a, b, window)
    if max(abs(dx), abs(dy)) > MAX_SHIFT * side:
        log.info("décalage du visage régénéré ignoré (%.0f, %.0f px)", dx, dy)
        return generated, "aucun"
    m = np.float32([[1, 0, -dx], [0, 1, -dy]])
    moved = cv2.warpAffine(generated, m, (side, side), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)
    return moved, f"décalage {-dx:.0f}, {-dy:.0f}"


def match_colors(original, generated, mask):
    """Ajuste la couleur moyenne (pondérée par le masque) du visage régénéré sur
    celle d'origine : le raccord du bord reste invisible."""
    import numpy as np

    w = mask[..., None]
    total = float(w.sum()) or 1.0
    diff = ((original.astype(np.float32) - generated.astype(np.float32)) * w).sum((0, 1))
    return np.clip(generated.astype(np.float32) + diff / total, 0, 255).astype(np.uint8)


def paste(image, box: tuple[int, int, int], patch, mask):
    """Recolle `patch` (tableau RGB, côté de la découpe) dans `image` (PIL)."""
    import numpy as np
    from PIL import Image

    x0, y0, side = box
    base = np.asarray(image.convert("RGB")).copy()
    region = base[y0:y0 + side, x0:x0 + side].astype(np.float32)
    w = mask[..., None]
    base[y0:y0 + side, x0:x0 + side] = np.clip(
        region * (1 - w) + patch.astype(np.float32) * w, 0, 255).astype(np.uint8)
    return Image.fromarray(base)


def refine(image, *, detect: Callable, generate: Callable, reference=None,
           margin: float = 2.0, extra: str = ""):
    """Image PIL au visage régénéré (inchangée s'il n'y a pas de visage).

    `detect(image)` → [(x, y, w, h), …] du plus grand au plus petit ;
    `generate(images, width, height, prompt)` → image PIL."""
    import numpy as np
    from PIL import Image

    faces = detect(image)
    if not faces:
        log.info("aucun visage détecté : image inchangée")
        return image
    box = crop_box(faces[0], image.size, margin)
    x0, y0, side = box
    crop = image.convert("RGB").crop((x0, y0, x0 + side, y0 + side))
    big = crop.resize((GEN_SIZE, GEN_SIZE), Image.Resampling.LANCZOS)
    refs = [big]
    if reference is not None:
        ref_faces = detect(reference)
        if ref_faces:
            rx, ry, rside = crop_box(ref_faces[0], reference.size, REF_MARGIN)
            reference = reference.crop((rx, ry, rx + rside, ry + rside))
        k = REF_SIZE / max(reference.size)  # agrandi ou réduit : même définition
        reference = reference.resize((max(16, round(reference.width * k)),
                                      max(16, round(reference.height * k))),
                                     Image.Resampling.LANCZOS)
        refs.append(reference.convert("RGB"))
    out = generate(refs, GEN_SIZE, GEN_SIZE, prompt(len(refs) > 1, extra))
    out = out.convert("RGB").resize((GEN_SIZE, GEN_SIZE), Image.Resampling.LANCZOS)
    # Visage d'origine dans le gros plan (mêmes coordonnées que la génération).
    k = GEN_SIZE / side
    face = faces[0]
    src_face = tuple((v - (x0 if i % 2 == 0 else y0)) * k if i < 2 or i >= 4 else v * k
                     for i, v in enumerate(face))
    found = detect(out)
    original = np.asarray(big)
    out, shift = align(original, np.asarray(out), found[0] if found else None, src_face)
    mask = blend_mask(GEN_SIZE, src_face[:4])
    out = match_colors(original, out, mask)
    patch = np.asarray(Image.fromarray(out).resize((side, side), Image.Resampling.LANCZOS))
    small_mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize(
        (side, side), Image.Resampling.BILINEAR), np.float32) / 255.0
    log.info("visage régénéré (%d px → %d px, recalage : %s)", side, GEN_SIZE, shift)
    return paste(image, box, patch, small_mask)

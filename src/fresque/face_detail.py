"""Détail du visage : le visage de l'image produite est régénéré en gros plan, puis
recollé à sa place.

1. Le plus grand visage est détecté (YuNet) et découpé avec une marge (cheveux,
   menton), en carré, puis agrandi à la taille de génération.
2. Le modèle régénère ce gros plan en le prenant pour image 1 : même cadrage, pose,
   expression et lumière. Avec un visage de référence (image 2, lui aussi recadré sur
   le visage), il reprend les traits de cette personne.
3. Le résultat est recalé sur le gros plan d'origine (5 points du visage : échelle,
   position et rotation du modèle compensées), ses couleurs moyennes ajustées, puis il est
   recollé avec un masque elliptique limité au visage (les cheveux d'origine restent),
   au bord progressif pris à l'intérieur et effacé là où les images diffèrent. La pose
   de la photo de référence n'intervient pas : son visage n'est jamais recollé.
4. Plusieurs essais : un visage déformé (5 points déplacés) est écarté, le plus
   ressemblant (SFace) gardé ; s'il ne fait pas mieux que l'original, l'image reste
   inchangée.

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
               feather: float = 0.12):
    """Masque elliptique (0..1) limité au visage (`face` : son cadre dans le gros plan ;
    les cheveux d'origine restent). Le bord progressif est pris à l'intérieur de
    l'ellipse : rien n'est recollé au-delà, où cheveux et cou diffèrent."""
    import cv2
    import numpy as np

    if face is None:
        face = (side * 0.25, side * 0.22, side * 0.5, side * 0.56)
    x, y, w, h = face[:4]
    sigma = max(1.0, w * feather)
    inset = 1.5 * sigma  # le flou ne déborde (presque) pas de l'ellipse
    mask = np.zeros((side, side), np.float32)
    center = (int(x + w / 2), int(y + h * 0.52))
    axes = (max(1, int(w * 0.5 - inset)), max(1, int(h * 0.56 - inset)))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
    k = int(sigma * 6) | 1
    return np.clip(cv2.GaussianBlur(mask, (k, k), sigma), 0.0, 1.0)


def agreement(original, generated, mask, tolerance: float = 24.0):
    """Réduit le masque sur son bord là où les deux images diffèrent nettement (mèche,
    contour décalé) : pas de « fantôme » dans le fondu. Le cœur du visage est gardé."""
    import cv2
    import numpy as np

    diff = np.abs(original.astype(np.float32) - generated.astype(np.float32)).mean(2)
    diff = cv2.GaussianBlur(diff, (0, 0), max(1.0, original.shape[0] / 256))
    agree = np.clip(1.0 - (diff - tolerance) / tolerance, 0.0, 1.0)
    core = np.clip((mask - 0.85) / 0.15, 0.0, 1.0)
    return mask * np.maximum(core, agree)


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


def geometry(src_face, dst_face) -> tuple[float, float] | None:
    """Comparaison par points de deux visages : (échelle, écart). L'écart est le plus
    grand déplacement d'un des 5 points une fois la similitude retirée, rapporté à la
    distance entre les yeux : au-delà de quelques %, le visage est déformé (traits
    déplacés, autre expression)."""
    import cv2
    import numpy as np

    src, dst = _points(src_face), _points(dst_face)
    if not src or not dst:
        return None
    src, dst = np.float32(src), np.float32(dst)
    m, _ = cv2.estimateAffinePartial2D(src, dst)
    if m is None:
        return None
    moved = np.c_[src, np.ones(5)] @ m.T
    eyes = max(1.0, float(np.linalg.norm(dst[0] - dst[1])))
    return float(np.hypot(m[0, 0], m[1, 0])), float(np.linalg.norm(moved - dst, axis=1).max()
                                                     / eyes)


MAX_DEFORM = 0.08  # écart des points au-delà duquel un essai est écarté
MIN_SAME = 0.5  # sans référence : ressemblance minimale avec le visage d'origine


def _crop_face(face, x0, y0, k):
    """Visage (cadre + points) exprimé dans le gros plan."""
    return tuple((v - (x0 if i % 2 == 0 else y0)) * k if i < 2 or i >= 4 else v * k
                 for i, v in enumerate(face[:14]))


def refine(image, *, detect: Callable, generate: Callable, reference=None,
           margin: float = 2.0, extra: str = "", attempts: int = 1,
           compare: Callable | None = None):
    """Image PIL au visage régénéré (inchangée s'il n'y a pas de visage, ou si aucun
    essai ne fait mieux que l'original).

    `detect(image)` → [(x, y, w, h, 5 points…), …] du plus grand au plus petit ;
    `generate(images, width, height, prompt, attempt=n)` → image PIL ;
    `compare(image_a, face_a, image_b, face_b)` → ressemblance (facultatif : sans elle,
    les essais sont départagés par leurs seuls points)."""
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
    refs, ref_face = [big], None
    if reference is not None:
        ref_faces = detect(reference)
        if ref_faces:
            rx, ry, rside = crop_box(ref_faces[0], reference.size, REF_MARGIN)
            reference = reference.crop((rx, ry, rx + rside, ry + rside))
        k = REF_SIZE / max(reference.size)  # agrandi ou réduit : même définition
        reference = reference.resize((max(16, round(reference.width * k)),
                                      max(16, round(reference.height * k))),
                                     Image.Resampling.LANCZOS).convert("RGB")
        refs.append(reference)
        found = detect(reference) if ref_faces else []
        ref_face = found[0] if found else None
    src_face = _crop_face(faces[0], x0, y0, GEN_SIZE / side)
    # Points plus précis mesurés sur le gros plan (le visage y est grand) ; le plus
    # proche du visage attendu, au cas où un autre apparaîtrait dans la découpe.
    near = [f for f in detect(big) if len(f) >= 14
            and abs(f[0] + f[2] / 2 - src_face[0] - src_face[2] / 2) < src_face[2] / 2
            and abs(f[1] + f[3] / 2 - src_face[1] - src_face[3] / 2) < src_face[3] / 2]
    if near:
        src_face = tuple(near[0][:14])
    original = np.asarray(big)
    mask = blend_mask(GEN_SIZE, src_face[:4])
    # Juge de la ressemblance : la référence, sinon le visage d'origine (garder la
    # personne en ajoutant des détails).
    judge = (reference, ref_face) if ref_face is not None else (big, src_face)

    def identity(img, face):
        return compare(judge[0], judge[1], img, face) if compare else 0.0

    best, before = None, identity(big, src_face) if ref_face is not None else None
    for attempt in range(max(1, attempts)):
        out = generate(refs, GEN_SIZE, GEN_SIZE, prompt(len(refs) > 1, extra),
                       attempt=attempt)
        out = out.convert("RGB").resize((GEN_SIZE, GEN_SIZE), Image.Resampling.LANCZOS)
        found = detect(out)
        geo = geometry(found[0], src_face) if found else None
        if found and geo is None and compare is not None:
            continue  # visage sans points : non jugeable
        if geo is not None and (geo[1] > MAX_DEFORM or not 0.6 < geo[0] < 1.6):
            log.info("essai %d écarté : visage déformé (écart %.0f %%, échelle %.2f)",
                     attempt + 1, geo[1] * 100, geo[0])
            continue
        moved, shift = align(original, np.asarray(out), found[0] if found else None,
                             src_face)
        moved = match_colors(original, moved, mask)
        final = agreement(original, moved, mask)
        blended = (original * (1 - final[..., None]) + moved * final[..., None]).astype(
            np.uint8)
        # Jugé sur le résultat recollé, tel qu'il sera dans l'image.
        similar = identity(Image.fromarray(blended), src_face) if compare else 0.0
        if compare and ref_face is None and similar < MIN_SAME:
            log.info("essai %d écarté : autre personne (%.3f)", attempt + 1, similar)
            continue
        # Départage : ressemblance, moins une pénalité de déformation et de recadrage.
        score = similar
        if geo is not None:
            score -= 0.5 * geo[1] + 0.1 * abs(float(np.log(geo[0])))
        log.info("essai %d : ressemblance %.3f (recalage : %s)", attempt + 1, similar,
                 shift)
        if best is None or score > best[0]:
            best = (score, similar, moved, final)
    if best is None:
        log.info("aucun essai retenu : image inchangée")
        return image
    _, similar, moved, final = best
    if before is not None and similar <= before:
        log.info("aucun essai plus ressemblant que l'original (%.3f ≤ %.3f) : image "
                 "inchangée", similar, before)
        return image
    patch = np.asarray(Image.fromarray(moved).resize((side, side),
                                                     Image.Resampling.LANCZOS))
    small_mask = np.asarray(Image.fromarray((final * 255).astype(np.uint8)).resize(
        (side, side), Image.Resampling.BILINEAR), np.float32) / 255.0
    log.info("visage régénéré (%d px → %d px, ressemblance %.3f%s)", side, GEN_SIZE,
             similar, "" if before is None else f", avant {before:.3f}")
    return paste(image, box, patch, small_mask)

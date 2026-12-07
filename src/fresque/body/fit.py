"""Ajustement de la forme et des proportions du corps sur la silhouette détourée.

SAM 3D Body tend à affiner les corps ronds. Ici, la pose et la caméra estimées restent
fixes, et seuls les coefficients de forme (45) et de proportions (28) bougent, pour que
le maillage projeté couvre la silhouette de la photo sans en déborder :

- couverture : chaque point du contour de la silhouette doit avoir un sommet projeté
  proche ;
- contenance : les sommets projetés doivent rester dans la silhouette (distance au
  masque, nulle dedans) ;
- régularisation vers l'estimation de départ.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

CONTOUR_POINTS = 1500


def _contour(mask: np.ndarray, count: int) -> np.ndarray:
    import cv2

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2), np.float32)
    pts = np.concatenate([c[:, 0] for c in contours]).astype(np.float32) + 0.5
    step = max(1, len(pts) // count)
    return pts[::step]


def _outside_distance(mask: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5).astype(
        np.float32)


def silhouette_fit(model, out: dict, mask: np.ndarray, *, iterations: int = 120,
                   strength: float = 1.0, regular: float = 0.05):
    """Forme et proportions ajustées (tenseurs 1 × 45 et 1 × 28) ; `out` est le résultat
    de `SAM3DBody.predict` pour la photo, `mask` la silhouette (H × W, 0/1)."""
    head = model.head_pose
    dev = out["shape"].device
    h, w = mask.shape
    scale_px = max(h, w)
    contour = torch.from_numpy(_contour(mask, CONTOUR_POINTS)).to(dev)
    if strength <= 0 or len(contour) < 10:
        return out["shape"].detach(), out["scale"].detach()
    dist = torch.from_numpy(_outside_distance(mask)).to(dev)[None, None] / scale_px
    shape0, scale0 = out["shape"].detach(), out["scale"].detach()
    shape = shape0.clone().requires_grad_(True)
    scale = scale0.clone().requires_grad_(True)
    t = out["cam_t"].detach()
    focal = out["focal"]
    principal = torch.tensor([w / 2, h / 2], device=dev)
    rest = dict(global_rot=out["global_rot"].detach(), body_pose=out["body_pose"].detach(),
                hand=out["hand"].detach())
    opt = torch.optim.Adam([shape, scale], lr=0.03)
    with torch.enable_grad():
        for _ in range(iterations):
            params = head.model_params(rest["global_rot"], rest["body_pose"], rest["hand"],
                                       scale)
            verts, _ = head.mesh(shape, params)
            v = verts[0] * verts.new_tensor([1, -1, -1]) + t[0]
            uv = v[:, :2] / v[:, 2:].clamp_min(1e-3) * focal + principal
            # Couverture : contour → sommet projeté le plus proche (en fraction d'image).
            d = torch.cdist(contour, uv)
            cover = d.min(dim=1).values.mean() / scale_px
            # Contenance : distance au masque des sommets projetés.
            grid = torch.stack([uv[:, 0] / w * 2 - 1, uv[:, 1] / h * 2 - 1], dim=-1)
            inside = F.grid_sample(dist, grid[None, :, None], align_corners=False,
                                   padding_mode="border").mean()
            reg = ((shape - shape0) ** 2).mean() + ((scale - scale0) ** 2).mean()
            loss = strength * (cover + inside) + regular * reg / 100
            opt.zero_grad()
            loss.backward()
            opt.step()
    return shape.detach(), scale.detach()

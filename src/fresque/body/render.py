"""Rendu d'un maillage en carte de profondeur (tampon de profondeur, PyTorch)."""

from __future__ import annotations

import numpy as np
import torch

CHUNK = 4_000_000  # pixels candidats traités à la fois


def rasterize(verts, faces, focal: float, principal, width: int, height: int):
    """Profondeur (H × W, +inf hors du maillage) d'un maillage dans le repère caméra
    (x à droite, y vers le bas, z devant l'objectif)."""
    dev = verts.device
    v = verts.float()
    z = v[:, 2].clamp_min(1e-4)
    u = v[:, 0] / z * focal + principal[0]
    w = v[:, 1] / z * focal + principal[1]
    tri = faces.long()
    tu, tw, tz = u[tri], w[tri], z[tri]  # F × 3
    x0 = torch.floor(tu.min(1).values - 0.5).clamp(0, width - 1)
    x1 = torch.ceil(tu.max(1).values - 0.5).clamp(0, width - 1)
    y0 = torch.floor(tw.min(1).values - 0.5).clamp(0, height - 1)
    y1 = torch.ceil(tw.max(1).values - 0.5).clamp(0, height - 1)
    keep = (x1 >= x0) & (y1 >= y0) & (tz.min(1).values > 1e-3)
    extent = torch.maximum(x1 - x0, y1 - y0) + 1
    order = torch.argsort(extent)
    order = order[keep[order]]
    depth = torch.full((height * width,), float("inf"), device=dev)
    start = 0
    n = order.numel()
    while start < n:
        k = int(extent[order[min(n - 1, start)]].item())
        count = max(1, CHUNK // (k * k))
        idx = order[start:start + count]
        k = int(extent[idx].max().item())
        idx = idx[: max(1, CHUNK // (k * k))]
        start += idx.numel()
        d = torch.arange(k, device=dev, dtype=torch.float32)
        px = x0[idx, None, None] + d[None, None, :]  # T × 1 × k
        py = y0[idx, None, None] + d[None, :, None]  # T × k × 1
        cx, cy = px + 0.5, py + 0.5
        a, b, c = tu[idx], tw[idx], tz[idx]
        ax, bx, cxv = (a[:, i, None, None] for i in range(3))
        ay, by, cyv = (b[:, i, None, None] for i in range(3))
        area = (bx - ax) * (cyv - ay) - (by - ay) * (cxv - ax)
        area = torch.where(area.abs() < 1e-12, torch.full_like(area, 1e-12), area)
        w0 = ((bx - cx) * (cyv - cy) - (by - cy) * (cxv - cx)) / area
        w1 = ((cxv - cx) * (ay - cy) - (cyv - cy) * (ax - cx)) / area
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (px <= x1[idx, None, None]) & (
            py <= y1[idx, None, None])
        zinv = (w0 / c[:, 0, None, None] + w1 / c[:, 1, None, None]
                + w2 / c[:, 2, None, None])
        zz = 1 / zinv.clamp_min(1e-8)
        lin = (py * width + px).long().expand_as(zz)
        depth.scatter_reduce_(0, lin[inside], zz[inside], reduce="amin")
    return depth.reshape(height, width)


def depth_image(depth) -> np.ndarray:
    """Profondeur → image en niveaux de gris (proche = clair, fond noir), étirée sur
    l'étendue du corps, comme les cartes des LoRA « refcontrol »."""
    d = depth.cpu().numpy() if torch.is_tensor(depth) else np.asarray(depth)
    body = np.isfinite(d)
    out = np.zeros(d.shape, np.uint8)
    if body.any():
        near, far = float(d[body].min()), float(d[body].max())
        v = (far - d[body]) / max(1e-6, far - near)
        out[body] = (1 + 254 * v).round().astype(np.uint8)
    return out

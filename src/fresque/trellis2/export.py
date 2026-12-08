"""Maillage TRELLIS.2 → fichier GLB texturé (PBR), en PyTorch pur (Fresque).

Remplace ``o_voxel.postprocess.to_glb`` (CuMesh, nvdiffrast, flex_gemm) :

1. nettoyage et simplification du maillage (fast-simplification, MIT) ;
2. dépliage UV (xatlas, MIT) ;
3. rastérisation des triangles dans l'espace UV, en PyTorch sur le GPU ;
4. échantillonnage trilinéaire des voxels de texture à la position 3D de
   chaque texel (couleur, métal, rugosité, alpha) ;
5. dilatation des textures pour éviter les coutures noires ;
6. écriture du GLB (glTF 2.0 binaire) sans bibliothèque tierce.
"""

from __future__ import annotations

import io
import json
import logging
import struct
import time
from pathlib import Path

import numpy as np
import torch

from .voxels import SparseIndex, sample_trilinear

log = logging.getLogger("fresque.trellis2")


# --- Maillage ---


def clean(vertices: torch.Tensor, faces: torch.Tensor):
    """Retire les faces dégénérées et les sommets non utilisés."""
    f = faces.long()
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f = f[ok]
    used, inv = torch.unique(f.reshape(-1), return_inverse=True)
    return vertices[used], inv.reshape(-1, 3)


def simplify(vertices: np.ndarray, faces: np.ndarray, target_faces: int):
    import fast_simplification

    if faces.shape[0] <= target_faces:
        return vertices, faces
    reduction = 1.0 - target_faces / faces.shape[0]
    v, f = fast_simplification.simplify(
        vertices.astype(np.float32), faces.astype(np.int32), reduction
    )
    return v.astype(np.float32), f.astype(np.int64)


def vertex_normals(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = torch.cross(b - a, c - a, dim=1)  # pondéré par l'aire
    n = torch.zeros_like(v)
    for i in range(3):
        n.index_add_(0, f[:, i], fn)
    return torch.nn.functional.normalize(n, dim=1)


def _morton(points: np.ndarray) -> np.ndarray:
    """Code de Morton 3D (10 bits par axe) : rapproche les faces voisines."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    q = ((points - lo) / np.maximum(hi - lo, 1e-9) * 1023).astype(np.uint64)

    def spread(x):
        x = (x | (x << np.uint64(16))) & np.uint64(0x030000FF)
        x = (x | (x << np.uint64(8))) & np.uint64(0x0300F00F)
        x = (x | (x << np.uint64(4))) & np.uint64(0x030C30C3)
        return (x | (x << np.uint64(2))) & np.uint64(0x09249249)

    return spread(q[:, 0]) | (spread(q[:, 1]) << np.uint64(1)) | (spread(q[:, 2]) << np.uint64(2))


def unwrap(
    vertices: np.ndarray, faces: np.ndarray, texture_size: int, faces_per_piece: int = 20_000
):
    """Dépliage UV : (sommets, faces, uv, indice du sommet d'origine).

    xatlas découpe les cartes de chaque maillage sur un cœur : le maillage est
    coupé en morceaux contigus (ordre de Morton des faces) ajoutés au même
    atlas, ce qui parallélise le calcul ; l'empaquetage reste commun.
    """
    import xatlas

    pieces = max(1, round(faces.shape[0] / faces_per_piece))
    order = np.argsort(_morton(vertices[faces].mean(axis=1)), kind="stable")
    groups = np.array_split(order, pieces)
    atlas = xatlas.Atlas()
    local = []
    for g in groups:
        f = faces[g]
        used, inv = np.unique(f.reshape(-1), return_inverse=True)
        local.append(used)
        atlas.add_mesh(vertices[used], inv.reshape(-1, 3).astype(np.uint32))
    chart = xatlas.ChartOptions()
    chart.max_iterations = 1
    pack = xatlas.PackOptions()
    pack.resolution = texture_size
    pack.padding = 2
    pack.bilinear = True
    pack.create_image = False
    atlas.generate(chart, pack)
    out_v, out_f, out_uv, out_map = [], [], [], []
    base = 0
    for i, used in enumerate(local):
        vmap, idx, uvs = atlas[i]
        gmap = used[vmap]
        out_v.append(vertices[gmap])
        out_f.append(idx.astype(np.int64) + base)
        out_uv.append(uvs.astype(np.float32))
        out_map.append(gmap)
        base += len(vmap)
    return (
        np.concatenate(out_v),
        np.concatenate(out_f),
        np.concatenate(out_uv),
        np.concatenate(out_map),
    )


# --- Cuisson des textures ---


@torch.no_grad()
def rasterize_uv(uvs: torch.Tensor, faces: torch.Tensor, size: int, chunk: int = 1 << 22):
    """Pour chaque texel couvert : indice de face et coordonnées barycentriques.

    Retourne (face_id [S, S] int64, -1 si vide ; bary [S, S, 3]).
    Le centre du texel (i, j) est en ((j + 0,5) / S, (i + 0,5) / S).
    """
    dev = uvs.device
    p = uvs[faces] * size - 0.5  # (F, 3, 2) en pixels
    lo = torch.floor(p.amin(dim=1)).long().clamp(0, size - 1)
    hi = torch.ceil(p.amax(dim=1)).long().clamp(0, size - 1)
    w = hi[:, 0] - lo[:, 0] + 1
    h = hi[:, 1] - lo[:, 1] + 1
    area = w * h
    face_id = torch.full((size * size,), -1, dtype=torch.long, device=dev)
    bary = torch.zeros(size * size, 3, device=dev)
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    denom = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    # Lots de faces dont la somme des boîtes englobantes tient dans ``chunk``.
    cum = torch.cumsum(area, 0)
    start = 0
    n = faces.shape[0]
    while start < n:
        base = cum[start - 1] if start else cum.new_zeros(())
        end = int(torch.searchsorted(cum, base + chunk, right=True))
        end = max(end, start + 1)
        sel = torch.arange(start, min(end, n), device=dev)
        counts = area[sel]
        fid = torch.repeat_interleave(sel, counts)
        offs = torch.arange(fid.shape[0], device=dev) - torch.repeat_interleave(
            torch.cumsum(counts, 0) - counts, counts
        )
        x = lo[fid, 0] + offs % w[fid]
        y = lo[fid, 1] + offs // w[fid]
        px, py = x.float(), y.float()
        d = denom[fid]
        l0 = (
            (b[fid, 1] - c[fid, 1]) * (px - c[fid, 0]) + (c[fid, 0] - b[fid, 0]) * (py - c[fid, 1])
        ) / d
        l1 = (
            (c[fid, 1] - a[fid, 1]) * (px - c[fid, 0]) + (a[fid, 0] - c[fid, 0]) * (py - c[fid, 1])
        ) / d
        l2 = 1 - l0 - l1
        eps = -1e-4
        inside = (l0 >= eps) & (l1 >= eps) & (l2 >= eps) & (d.abs() > 1e-12)
        pix = (y * size + x)[inside]
        face_id[pix] = fid[inside]
        bary[pix] = torch.stack([l0, l1, l2], 1)[inside].clamp(0, 1)
        start = min(end, n)
    return face_id.view(size, size), bary.view(size, size, 3)


@torch.no_grad()
def dilate(img: torch.Tensor, mask: torch.Tensor, iterations: int = 16) -> torch.Tensor:
    """Étend les texels valides sur leurs voisins vides (moyenne 3×3 répétée)."""
    x = img.permute(2, 0, 1)[None] * mask[None, None]
    m = mask[None, None].float()
    for _ in range(iterations):
        s = torch.nn.functional.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        c = torch.nn.functional.avg_pool2d(m, 3, 1, 1, count_include_pad=False)
        grow = (m == 0) & (c > 0)
        x = torch.where(grow, s / c.clamp(min=1e-8), x)
        m = torch.where(grow, torch.ones_like(m), m)
    if (m == 0).any():  # reste : couleur moyenne
        mean = (x * m).sum(dim=(2, 3), keepdim=True) / m.sum().clamp(min=1)
        x = torch.where(m > 0, x, mean)
    return x[0].permute(1, 2, 0)


# --- glTF binaire ---


def _png(arr: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False, compress_level=6)
    return buf.getvalue()


def _jpeg(arr: np.ndarray, quality: int = 92) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def write_glb(
    path: Path,
    positions,
    normals,
    uvs,
    indices,
    base_color: np.ndarray,
    metal_rough: np.ndarray,
    double_sided: bool = True,
) -> None:
    """Écrit un GLB : un maillage, un matériau PBR opaque à deux textures.

    Comme la référence de Microsoft, le matériau est toujours opaque : l'alpha
    prédit (verre…) n'est pas fiable et le mode « BLEND » trie mal les faces.
    """
    color_bytes, color_mime = _jpeg(np.ascontiguousarray(base_color[..., :3])), "image/jpeg"
    mr_bytes = _png(metal_rough)

    chunks: list[bytes] = []
    views = []
    accessors = []

    def add_view(data: bytes, target=None) -> int:
        offset = sum(len(c) for c in chunks)
        chunks.append(data + b"\0" * (-len(data) % 4))
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target:
            view["target"] = target
        views.append(view)
        return len(views) - 1

    def add_accessor(arr: np.ndarray, kind: str, comp: int, target: int, minmax=False) -> int:
        view = add_view(arr.tobytes(), target)
        acc = {"bufferView": view, "componentType": comp, "count": int(arr.shape[0]), "type": kind}
        if minmax:
            acc["min"] = arr.min(axis=0).tolist()
            acc["max"] = arr.max(axis=0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    pos = add_accessor(positions.astype(np.float32), "VEC3", 5126, 34962, minmax=True)
    nor = add_accessor(normals.astype(np.float32), "VEC3", 5126, 34962)
    tex = add_accessor(uvs.astype(np.float32), "VEC2", 5126, 34962)
    idx = add_accessor(indices.astype(np.uint32).reshape(-1), "SCALAR", 5125, 34963)
    img_color = add_view(color_bytes)
    img_mr = add_view(mr_bytes)

    gltf = {
        "asset": {"version": "2.0", "generator": "Fresque (TRELLIS.2)"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": pos, "NORMAL": nor, "TEXCOORD_0": tex},
                        "indices": idx,
                        "material": 0,
                    }
                ]
            }
        ],
        "materials": [
            {
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 1},
                    "metallicFactor": 1.0,
                    "roughnessFactor": 1.0,
                },
                "alphaMode": "OPAQUE",
                "doubleSided": double_sided,
            }
        ],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [
            {"bufferView": img_color, "mimeType": color_mime},
            {"bufferView": img_mr, "mimeType": "image/png"},
        ],
        "textures": [{"source": 0, "sampler": 0}, {"source": 1, "sampler": 0}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": sum(len(c) for c in chunks)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    binary = b"".join(chunks)
    total = 12 + 8 + len(js) + 8 + len(binary)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(binary), 0x004E4942) + binary)


# --- Chaîne complète ---


@torch.no_grad()
def to_glb(
    result,
    path: Path,
    *,
    target_faces: int = 200_000,
    texture_size: int = 2048,
    device="cuda",
    progress=None,
) -> dict:
    """Simplifie, déplie, texture et écrit ``result`` (``pipeline.Result``) en GLB."""
    say = progress or (lambda s: None)
    t = {}
    clock = time.perf_counter()

    def lap(name):
        nonlocal clock
        now = time.perf_counter()
        t[name] = round(now - clock, 2)
        clock = now

    dev = torch.device(device)
    say("simplification")
    v, f = clean(result.vertices.float().cpu(), result.faces.cpu())
    v, f = simplify(v.numpy(), f.numpy(), target_faces)
    lap("simplification")

    say("dépliage UV")
    v2, f2, uv, _ = unwrap(v, f, texture_size)
    lap("dépliage UV")

    say("textures")
    vt = torch.from_numpy(v2).to(dev)
    ft = torch.from_numpy(f2).to(dev)
    ut = torch.from_numpy(uv).to(dev)
    normals = vertex_normals(vt, ft)
    face_id, bary = rasterize_uv(ut, ft, texture_size)
    mask = face_id >= 0
    fid = face_id[mask]
    pos = (vt[ft[fid]] * bary[mask].unsqueeze(-1)).sum(dim=1)  # (T, 3) dans [-0,5 ; 0,5]
    coords = result.voxel_coords.to(dev)
    attrs = result.voxel_attrs.to(dev).float()
    grid_pts = (pos + 0.5) * result.resolution
    sampled = sample_trilinear(attrs, coords, grid_pts, SparseIndex(coords))
    tex = torch.zeros(texture_size, texture_size, attrs.shape[1], device=dev)
    tex[mask] = sampled
    tex = dilate(tex, mask.float())
    tex = (tex.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    lap("textures")

    say("écriture du GLB")
    base_color = np.concatenate([tex[..., 0:3], tex[..., 5:6]], axis=-1)
    metal_rough = np.concatenate(
        [np.zeros_like(tex[..., 3:4]), tex[..., 4:5], tex[..., 3:4]], axis=-1
    )
    # glTF : y vers le haut. TRELLIS : z vers le haut.
    pos_out = np.stack([v2[:, 0], v2[:, 2], -v2[:, 1]], axis=1)
    n = normals.cpu().numpy()
    nor_out = np.stack([n[:, 0], n[:, 2], -n[:, 1]], axis=1)
    uv_out = uv.copy()
    uv_out[:, 1] = 1 - uv_out[:, 1]
    # L'image est stockée ligne 0 en haut : le texel (i, j) a été rastérisé en v = (i+0,5)/S,
    # on la retourne pour que v = 1 - (i+0,5)/S tombe sur la bonne ligne.
    write_glb(
        Path(path), pos_out, nor_out, uv_out, f2, base_color[::-1].copy(), metal_rough[::-1].copy()
    )
    lap("écriture")
    t["faces"] = int(f2.shape[0])
    return t

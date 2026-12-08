"""Grilles de voxels creuses en PyTorch pur (Fresque).

Remplace la table de hachage CUDA d'o-voxel et ``grid_sample_3d`` de
flex_gemm :

- ``SparseIndex`` : retrouve l'indice d'un voxel à partir de ses coordonnées
  (clés linéarisées triées + ``searchsorted``) ;
- ``flexible_dual_grid_to_mesh`` : maillage à partir de la grille duale
  flexible décodée par le VAE de forme (adapté d'o-voxel, MIT, Microsoft) ;
- ``sample_trilinear`` : interpolation trilinéaire des attributs d'une
  grille creuse (les coins absents sont ignorés et les poids renormalisés).
"""

from __future__ import annotations

import torch


class SparseIndex:
    """Index coordonnée -> rang pour des voxels (N, 3) entiers et uniques."""

    def __init__(self, coords: torch.Tensor):
        c = coords.long()
        self.lo = c.amin(dim=0) - 1
        self.dims = c.amax(dim=0) - self.lo + 2
        keys = self._keys(c)
        self.sorted_keys, self.order = torch.sort(keys)
        self.n = c.shape[0]

    def _keys(self, c: torch.Tensor) -> torch.Tensor:
        c = c - self.lo
        return (c[..., 0] * self.dims[1] + c[..., 1]) * self.dims[2] + c[..., 2]

    def lookup(self, coords: torch.Tensor) -> torch.Tensor:
        """Rang de chaque coordonnée (forme quelconque [..., 3]), -1 si absente."""
        c = coords.long()
        inside = ((c - self.lo) >= 0).all(-1) & ((c - self.lo) < self.dims).all(-1)
        q = self._keys(c.clamp(min=self.lo, max=self.lo + self.dims - 1))
        pos = (
            torch.searchsorted(self.sorted_keys, q.reshape(-1))
            .clamp_(max=self.n - 1)
            .reshape(q.shape)
        )
        found = inside & (self.sorted_keys[pos] == q)
        return torch.where(found, self.order[pos], -1)


# Voxels qui partagent une arête de la grille primale, pour chaque axe.
_EDGE_NEIGHBORS = (
    ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),  # axe x
    ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),  # axe y
    ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),  # axe z
)
_QUAD_SPLIT_1 = (0, 1, 2, 0, 2, 3)
_QUAD_SPLIT_2 = (0, 1, 3, 3, 1, 2)


@torch.no_grad()
def flexible_dual_grid_to_mesh(
    coords: torch.Tensor,
    dual_vertices: torch.Tensor,
    intersected_flag: torch.Tensor,
    split_weight: torch.Tensor | None,
    aabb=((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)),
    grid_size: int = 256,
):
    """Extrait un maillage triangulé d'une grille duale flexible.

    coords : (N, 3) voxels actifs ; dual_vertices : (N, 3) position du sommet
    dual dans son voxel ; intersected_flag : (N, 3) booléens, l'arête primale
    du voxel le long de x/y/z coupe la surface ; split_weight : (N, 1) poids
    qui choisit la diagonale de découpe de chaque quadrilatère.
    """
    device = coords.device
    aabb = torch.as_tensor(aabb, dtype=torch.float32, device=device)
    voxel_size = (aabb[1] - aabb[0]) / grid_size
    n = coords.shape[0]

    index = SparseIndex(coords)
    offsets = torch.tensor(_EDGE_NEIGHBORS, dtype=torch.long, device=device)  # (3, 4, 3)
    neighbors = coords.long().reshape(n, 1, 1, 3) + offsets.unsqueeze(0)  # (N, 3, 4, 3)
    connected = neighbors[intersected_flag]  # (M, 4, 3)
    quads = index.lookup(connected)  # (M, 4)
    quads = quads[(quads >= 0).all(dim=1)]

    vertices = (coords.float() + dual_vertices.float()) * voxel_size + aabb[0]
    split_1 = torch.tensor(_QUAD_SPLIT_1, device=device)
    split_2 = torch.tensor(_QUAD_SPLIT_2, device=device)
    if split_weight is None:

        def flatness(tris):
            a, b, c, d = (vertices[tris[:, i]] for i in (0, 1, 2, 3))
            n0 = torch.cross(b - a, c - a, dim=1)
            n1 = torch.cross(c - b, d - b, dim=1)
            return (n0 * n1).sum(dim=1, keepdim=True).abs()

        t1, t2 = quads[:, split_1], quads[:, split_2]
        faces = torch.where(flatness(t1) > flatness(t2), t1, t2)
    else:
        w = split_weight.float().reshape(-1)[quads]
        faces = torch.where(
            (w[:, 0] * w[:, 2] > w[:, 1] * w[:, 3]).unsqueeze(1),
            quads[:, split_1],
            quads[:, split_2],
        )
    return vertices, faces.reshape(-1, 3).int()


@torch.no_grad()
def sample_trilinear(
    attrs: torch.Tensor,
    coords: torch.Tensor,
    points: torch.Tensor,
    index: SparseIndex | None = None,
    chunk: int = 1 << 21,
) -> torch.Tensor:
    """Attributs (N, C) des voxels ``coords`` interpolés aux ``points`` (M, 3).

    Les points sont exprimés en unités de voxel : le voxel i couvre [i, i+1)
    et son centre est en i + 0,5. Les coins absents de la grille creuse sont
    ignorés et les poids restants renormalisés ; un point sans aucun voisin
    reçoit l'attribut du voxel actif le plus proche sur les 27 alentours, ou
    zéro.
    """
    index = index or SparseIndex(coords)
    out = attrs.new_zeros(points.shape[0], attrs.shape[1])
    corners = torch.tensor(
        [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], device=points.device
    )
    around = sorted(
        ([i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)),
        key=lambda v: v[0] ** 2 + v[1] ** 2 + v[2] ** 2,
    )
    around = torch.tensor(around, device=points.device)  # du plus proche au plus loin
    for s in range(0, points.shape[0], chunk):
        p = points[s : s + chunk].float() - 0.5
        base = torch.floor(p)
        frac = p - base
        cidx = index.lookup(base.long().unsqueeze(1) + corners)  # (m, 8)
        wc = torch.where(corners.bool(), frac.unsqueeze(1), 1 - frac.unsqueeze(1)).prod(-1)
        wc = wc * (cidx >= 0)
        total = wc.sum(dim=1, keepdim=True)
        vals = attrs[cidx.clamp(min=0)].float()  # (m, 8, C)
        res = (vals * wc.unsqueeze(-1)).sum(dim=1) / total.clamp(min=1e-8)
        empty = total.squeeze(1) <= 0
        if empty.any():
            cell = torch.floor(points[s : s + chunk][empty].float()).long()
            nidx = index.lookup(cell.unsqueeze(1) + around)  # (e, 27)
            first = torch.where(nidx >= 0, torch.arange(27, device=points.device), 27).amin(dim=1)
            ok = first < 27
            pick = nidx.gather(1, first.clamp(max=26).unsqueeze(1)).squeeze(1)
            fill = torch.where(ok.unsqueeze(1), attrs[pick.clamp(min=0)].float(), 0.0)
            res[empty] = fill
        out[s : s + chunk] = res.to(out.dtype)
    return out

"""Cuisson du relief : carte de normales et occlusion ambiante (Fresque, PyTorch pur).

Le maillage exporté est simplifié (quelques centaines de milliers de faces au lieu
de plusieurs millions) : les gravures, coutures et arêtes fines disparaissent de la
géométrie. On les rend à l'éclairage :

- **carte de normales** : les normales du maillage complet sont moyennées dans les
  voxels de texture, interpolées à la position 3D de chaque texel, puis exprimées
  dans le repère tangent du maillage simplifié (convention glTF : tangente selon
  +u, bitangente = normale × tangente × w) ;
- **occlusion ambiante** : depuis chaque texel, des rayons répartis sur
  l'hémisphère (densité en cosinus) avancent dans une grille d'occupation du
  maillage complet, intérieur des volumes compris ; la part de rayons arrêtés près
  de la surface assombrit les creux. Les rayons partent des deux côtés de la
  surface et le plus dégagé l'emporte : l'orientation des faces n'importe pas, et
  les parois minces (verre, tôle), dont les deux faces se superposent presque,
  reçoivent la même valeur des deux côtés.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .voxels import SparseIndex, sample_trilinear

# --- Normales ---


def mesh_vertex_normals(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Normales des sommets, pondérées par l'aire des faces."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = torch.cross(b - a, c - a, dim=1)
    n = torch.zeros_like(v)
    for i in range(3):
        n.index_add_(0, f[:, i], fn)
    return F.normalize(n, dim=1)


_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _outer(n: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Produits n·nᵀ (6 composantes : xx, yy, zz, xy, xz, yz), pondérés."""
    return torch.stack([n[:, a] * n[:, b] for a, b in _PAIRS], dim=1) * weight.unsqueeze(1)


def _apply(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Tenseurs symétriques (6 composantes) appliqués aux vecteurs v (T, 3)."""
    xx, yy, zz, xy, xz, yz = m.unbind(1)
    x, y, z = v.unbind(1)
    return torch.stack([xx * x + xy * y + xz * z,
                        xy * x + yy * y + yz * z,
                        xz * x + yz * y + zz * z], dim=1)


@torch.no_grad()
def voxel_normal_tensors(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    coords: torch.Tensor,
    resolution: int,
    index: SparseIndex | None = None,
    grow: int = 2,
) -> torch.Tensor:
    """Orientation moyenne de la surface du maillage complet dans chacun des voxels
    ``coords`` : somme des n·nᵀ des faces (pondérés par l'aire), (N, 6).

    Un tenseur ne dépend pas du sens des normales : les deux faces d'une paroi mince
    ou des faces mal orientées s'additionnent au lieu de s'annuler. Les sommets sont
    dans [-0,5 ; 0,5]³. Un voxel sans face reçoit la somme de ses voisins (``grow``
    passes), pour que l'interpolation ne tombe pas à zéro.
    """
    index = index or SparseIndex(coords)
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    fn = torch.cross(b - a, c - a, dim=1)
    area = fn.norm(dim=1)
    cell = torch.floor(((a + b + c) / 3 + 0.5) * resolution).long()
    slot = index.lookup(cell)
    keep = (slot >= 0) & (area > 0)
    acc = torch.zeros(coords.shape[0], 6, device=coords.device)
    acc.index_add_(0, slot[keep], _outer(fn[keep] / area[keep, None], area[keep]))
    trace = acc[:, :3].sum(dim=1)
    have = trace > 0
    around = torch.tensor(
        [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
         if (i, j, k) != (0, 0, 0)],
        device=coords.device,
    )
    for _ in range(grow):
        missing = (~have).nonzero().squeeze(1)
        if missing.numel() == 0:
            break
        nb = index.lookup(coords[missing].long().unsqueeze(1) + around)  # (m, 26)
        vals = acc[nb.clamp(min=0)] * ((nb >= 0) & have[nb.clamp(min=0)]).unsqueeze(-1)
        total = vals.sum(dim=1)
        ok = total[:, :3].sum(dim=1) > 0
        acc[missing[ok]] = total[ok]
        have[missing[ok]] = True
    return acc / acc[:, :3].sum(dim=1, keepdim=True).clamp(min=1e-20)  # trace 1


@torch.no_grad()
def vertex_tangents(
    v: torch.Tensor, f: torch.Tensor, uv: torch.Tensor, n: torch.Tensor
) -> torch.Tensor:
    """Tangentes (V, 4) : xyz selon +u, w = ±1 (sens de la bitangente selon +v).

    Méthode de Lengyel, accumulée par sommet ; les coutures UV ayant déjà
    dupliqué les sommets, chaque carte garde son propre repère.
    """
    a, b, c = f[:, 0], f[:, 1], f[:, 2]
    e1, e2 = v[b] - v[a], v[c] - v[a]
    d1, d2 = uv[b] - uv[a], uv[c] - uv[a]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = torch.where(r.abs() > 1e-12, 1.0 / r, torch.zeros_like(r)).unsqueeze(1)
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r
    bt = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
    tan = torch.zeros_like(v)
    bit = torch.zeros_like(v)
    for i in (a, b, c):
        tan.index_add_(0, i, t)
        bit.index_add_(0, i, bt)
    tan = tan - n * (n * tan).sum(dim=1, keepdim=True)  # Gram-Schmidt
    bad = tan.norm(dim=1) < 1e-10
    if bad.any():  # aucune information UV : une tangente quelconque, orthogonale
        alt = torch.where(
            n[bad, 0:1].abs() < 0.9,
            torch.tensor([1.0, 0, 0], device=v.device),
            torch.tensor([0, 1.0, 0], device=v.device),
        )
        tan[bad] = alt - n[bad] * (n[bad] * alt).sum(dim=1, keepdim=True)
    tan = F.normalize(tan, dim=1)
    w = torch.where((torch.cross(n, tan, dim=1) * bit).sum(dim=1) < 0, -1.0, 1.0)
    return torch.cat([tan, w.unsqueeze(1)], dim=1)


@torch.no_grad()
def tangent_space_normals(
    detail: torch.Tensor,
    fid: torch.Tensor,
    bary: torch.Tensor,
    faces: torch.Tensor,
    normals: torch.Tensor,
    tangents: torch.Tensor,
) -> torch.Tensor:
    """Normales ``detail`` (T, 3), en espace objet, exprimées dans le repère tangent
    interpolé de chaque texel (face ``fid``, coordonnées ``bary``). Comme le fait le
    nuanceur d'un lecteur glTF : N et T interpolés, T orthogonalisé, B = N × T × w."""
    tri = faces[fid]
    w = bary.unsqueeze(-1)
    n = F.normalize((normals[tri] * w).sum(dim=1), dim=1)
    t = (tangents[tri][..., :3] * w).sum(dim=1)
    t = F.normalize(t - n * (n * t).sum(dim=1, keepdim=True), dim=1)
    sign = torch.where(tangents[tri[:, 0], 3] < 0, -1.0, 1.0).unsqueeze(1)
    b = torch.cross(n, t, dim=1) * sign
    d = detail
    # Normale de détail absente (aucun voxel autour) : celle du maillage simplifié.
    d = torch.where(d.norm(dim=1, keepdim=True) > 0.5, d, n)
    # Repli si la normale de détail passe derrière la surface (bruit, coin) :
    # on la ramène dans l'hémisphère de la face.
    back = (d * n).sum(dim=1, keepdim=True)
    d = torch.where(back < 0.05, F.normalize(d + n * (0.05 - back), dim=1), d)
    return torch.stack([(d * t).sum(1), (d * b).sum(1), (d * n).sum(1)], dim=1)


# --- Occlusion ambiante ---


def hemisphere_directions(count: int, device) -> torch.Tensor:
    """``count`` directions de l'hémisphère z > 0, réparties en spirale de Fibonacci
    avec une densité en cosinus (comme l'éclairage diffus)."""
    i = torch.arange(count, device=device, dtype=torch.float32) + 0.5
    r = torch.sqrt(i / count)  # disque uniforme → hémisphère en cosinus
    phi = i * math.pi * (3.0 - math.sqrt(5.0))
    x, y = r * torch.cos(phi), r * torch.sin(phi)
    return torch.stack([x, y, torch.sqrt((1 - r * r).clamp(min=0))], dim=1)


@torch.no_grad()
def occupancy_grid(vertices: torch.Tensor, faces: torch.Tensor, size: int) -> torch.Tensor:
    """Grille (size³) des cellules traversées par la surface du maillage complet."""
    grid = torch.zeros(size, size, size, dtype=torch.bool, device=vertices.device)
    pts = torch.cat([vertices, vertices[faces].mean(dim=1)])
    cell = torch.floor((pts + 0.5) * size).long().clamp(0, size - 1)
    grid[cell[:, 0], cell[:, 1], cell[:, 2]] = True
    return grid


@torch.no_grad()
def fill_interior(surface: torch.Tensor, max_iterations: int | None = None) -> torch.Tensor:
    """Grille pleine : la surface plus tout ce que l'extérieur n'atteint pas.

    L'extérieur est propagé depuis le bord de la grille, de cellule libre en cellule
    libre par les faces (6-connexité, pour ne pas fuir en diagonale à travers une
    paroi d'une cellule)."""
    free = ~surface
    outside = torch.zeros_like(surface)
    for sl in ((0,), (-1,)):
        outside[sl[0]] = free[sl[0]]
        outside[:, sl[0]] = free[:, sl[0]]
        outside[:, :, sl[0]] = free[:, :, sl[0]]
    limit = max_iterations or 4 * surface.shape[0]
    for i in range(limit):
        grown = outside.clone()
        grown[1:] |= outside[:-1]
        grown[:-1] |= outside[1:]
        grown[:, 1:] |= outside[:, :-1]
        grown[:, :-1] |= outside[:, 1:]
        grown[:, :, 1:] |= outside[:, :, :-1]
        grown[:, :, :-1] |= outside[:, :, 1:]
        grown &= free
        if i % 16 == 15 and torch.equal(grown, outside):
            break
        outside = grown
    return ~outside


@torch.no_grad()
def ambient_occlusion(
    points: torch.Tensor,
    normals: torch.Tensor,
    grid: torch.Tensor,
    rays: int = 32,
    distance: float = 0.15,
    chunk: int = 1 << 17,
    two_sided: bool = True,
) -> torch.Tensor:
    """Accessibilité (T,) dans [0, 1] des points (T, 3) de normales (T, 3) :
    1 = à découvert, 0 = au fond d'un creux. ``grid`` : occupation pleine (voir
    ``fill_interior``) ; avec ``two_sided``, le côté de la surface le plus dégagé.

    Les rayons partent à deux cellules de la surface (pour ne pas se heurter à
    elle-même) et avancent d'une cellule à la fois jusqu'à ``distance`` (même unité
    que les points, objet dans [-0,5 ; 0,5]³). Un obstacle proche compte plus qu'un
    lointain.
    """
    if two_sided:
        return torch.maximum(
            ambient_occlusion(points, normals, grid, rays, distance, chunk, False),
            ambient_occlusion(points, -normals, grid, rays, distance, chunk, False),
        )
    size = grid.shape[0]
    cell = 1.0 / size
    steps = max(2, int(distance / cell))
    dirs_local = hemisphere_directions(rays, points.device)  # (R, 3)
    flat = grid.reshape(-1)
    out = torch.empty(points.shape[0], device=points.device)
    # Rotation aléatoire autour de la normale, différente par texel : le bruit qui en
    # résulte est plus doux que des motifs en bandes.
    gen = torch.Generator(device=points.device).manual_seed(0)
    for s in range(0, points.shape[0], chunk):
        p, n = points[s : s + chunk], normals[s : s + chunk]
        m = p.shape[0]
        helper = torch.where(
            n[:, 0:1].abs() < 0.9,
            torch.tensor([1.0, 0, 0], device=p.device),
            torch.tensor([0, 1.0, 0], device=p.device),
        )
        t = F.normalize(torch.cross(helper, n, dim=1), dim=1)
        b = torch.cross(n, t, dim=1)
        angle = torch.rand(m, 1, generator=gen, device=p.device) * (2 * math.pi)
        t, b = t * angle.cos() + b * angle.sin(), b * angle.cos() - t * angle.sin()
        d = (
            dirs_local[None, :, 0:1] * t[:, None]
            + dirs_local[None, :, 1:2] * b[:, None]
            + dirs_local[None, :, 2:3] * n[:, None]
        )  # (m, R, 3)
        origin = (p + n * (2.0 * cell))[:, None]  # (m, 1, 3)
        weight = torch.zeros(m, rays, device=p.device)
        alive = torch.ones(m, rays, dtype=torch.bool, device=p.device)
        for k in range(1, steps + 1):
            q = origin + d * (k * cell)
            c = torch.floor((q + 0.5) * size).long()
            inside = ((c >= 0) & (c < size)).all(dim=-1)
            c = c.clamp(0, size - 1)
            hit = flat[(c[..., 0] * size + c[..., 1]) * size + c[..., 2]] & inside & alive
            weight = torch.where(hit, 1.0 - (k - 1) / steps, weight)
            alive &= ~hit
            if not alive.any():
                break
        out[s : s + chunk] = 1.0 - weight.mean(dim=1)
    return out


@torch.no_grad()
def detail_normals_at(
    points: torch.Tensor,
    base: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    coords: torch.Tensor,
    resolution: int,
    index: SparseIndex | None = None,
    iterations: int = 4,
) -> torch.Tensor:
    """Normale du maillage complet au voisinage de chaque point (T, 3), du même côté
    que ``base`` (normale du maillage simplifié en ce point), ou zéro.

    Direction principale du tenseur interpolé, par itération de la puissance à
    partir de ``base`` : le signe suit ainsi la face qui reçoit la carte.
    """
    index = index or SparseIndex(coords)
    m = sample_trilinear(
        voxel_normal_tensors(vertices, faces, coords, resolution, index),
        coords, (points + 0.5) * resolution, index,
    )
    d = base
    for _ in range(iterations):
        d = F.normalize(_apply(m, d), dim=1)
    return torch.where((m[:, :3].sum(dim=1) > 0).unsqueeze(1), d, torch.zeros_like(d))

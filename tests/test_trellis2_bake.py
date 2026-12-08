"""Cuisson du relief (carte de normales, occlusion ambiante) — sans modèle, sur CPU."""

import json
import struct

import numpy as np
import pytest
import torch

from fresque.trellis2 import bake
from fresque.trellis2.export import write_glb


def _grid_plane(n=8, z=0.0, flip_half=False):
    """Plan z = cste en (n × n) quadrilatères, dans [-0,4 ; 0,4]², normale +z ;
    `flip_half` : la moitié des faces à l'envers (orientation incohérente)."""
    xs = torch.linspace(-0.4, 0.4, n + 1)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    v = torch.stack([gx.reshape(-1), gy.reshape(-1), torch.full(((n + 1) ** 2,), z)], 1)
    faces = []
    for i in range(n):
        for j in range(n):
            a, b = i * (n + 1) + j, (i + 1) * (n + 1) + j
            faces += [[a, b, b + 1], [a, b + 1, a + 1]]
    f = torch.tensor(faces)
    if flip_half:
        f[::2] = f[::2][:, [0, 2, 1]]
    return v, f


def test_tangentes_selon_u_et_sens_de_v():
    v = torch.tensor([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    f = torch.tensor([[0, 1, 2]])
    n = torch.tensor([[0.0, 0, 1]] * 3)
    t = bake.vertex_tangents(v, f, v[:, :2].clone(), n)
    torch.testing.assert_close(t, torch.tensor([[1.0, 0, 0, 1]] * 3))
    flipped = v[:, :2].clone()
    flipped[:, 1] = 1 - flipped[:, 1]  # v retourné (comme dans le GLB) : bitangente inversée
    assert (bake.vertex_tangents(v, f, flipped, n)[:, 3] == -1).all()


def test_normale_identique_donne_le_bleu_neutre():
    f = torch.tensor([[0, 1, 2]])
    n = torch.tensor([[0.0, 0, 1]] * 3)
    t = torch.tensor([[1.0, 0, 0, 1]] * 3)
    bary = torch.full((4, 3), 1 / 3)
    detail = torch.tensor([[0.0, 0, 1]] * 3 + [[0.6, 0, 0.8]])
    out = bake.tangent_space_normals(detail, torch.zeros(4, dtype=torch.long), bary, f, n, t)
    torch.testing.assert_close(out[:3], torch.tensor([[0.0, 0, 1]] * 3))
    torch.testing.assert_close(out[3], torch.tensor([0.6, 0, 0.8]))  # penchée selon +u


@pytest.mark.parametrize("flip_half", [False, True])
def test_normales_de_detail_suivent_la_face_qui_les_recoit(flip_half):
    v, f = _grid_plane(16, flip_half=flip_half)
    res = 64
    coords = torch.unique(torch.floor((v[f].mean(1) + 0.5) * res).long(), dim=0)
    pts = torch.tensor([[0.05, -0.1, 0.0], [0.2, 0.1, 0.0]])
    for sign in (1.0, -1.0):  # la face qui reçoit la carte peut regarder en bas
        base = torch.tensor([[0.0, 0, sign]] * 2)
        d = bake.detail_normals_at(pts, base, v, f, coords, res)
        torch.testing.assert_close(d, base, atol=1e-4, rtol=0)


def test_remplissage_d_une_boite_fermee():
    surface = torch.zeros(12, 12, 12, dtype=torch.bool)
    surface[2:10, 2:10, 2:10] = True
    surface[3:9, 3:9, 3:9] = False  # coque d'une cellule d'épaisseur
    solid = bake.fill_interior(surface)
    assert solid[5, 5, 5] and not solid[0, 0, 0] and not solid[11, 5, 5]
    surface[2, 5, 5] = False  # un trou : l'extérieur entre
    assert not bake.fill_interior(surface)[5, 5, 5]


def test_occlusion_d_un_plan_et_d_un_coin():
    size = 64
    grid = torch.zeros(size, size, size, dtype=torch.bool)
    floor = size // 2
    grid[:, :, floor] = True  # sol z = 0
    grid[floor, :, floor:] = True  # mur x = 0, côté z > 0
    solid = bake.fill_interior(grid)
    up = torch.tensor([[0.0, 0, 1]])
    open_ = bake.ambient_occlusion(torch.tensor([[0.3, 0.0, 0.0]]), up, solid, two_sided=False)
    corner = bake.ambient_occlusion(torch.tensor([[0.02, 0.0, 0.0]]), up, solid,
                                    two_sided=False)
    assert open_.item() > 0.95 and corner.item() < 0.85
    # Normale à l'envers : le calcul des deux côtés retrouve la même valeur.
    flipped = bake.ambient_occlusion(torch.tensor([[0.3, 0.0, 0.0]]), -up, solid)
    assert flipped.item() == pytest.approx(open_.item(), abs=1e-6)


def test_glb_avec_normales_et_occlusion(tmp_path):
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    path = tmp_path / "t.glb"
    write_glb(path, pos, np.tile([0, 0, 1], (3, 1)), pos[:, :2], np.array([[0, 1, 2]]),
              np.zeros((4, 4, 4), np.uint8), np.zeros((4, 4, 3), np.uint8),
              tangents=np.tile([1, 0, 0, 1], (3, 1)),
              normal_map=np.full((4, 4, 3), 128, np.uint8), occlusion=True)
    data = path.read_bytes()
    n = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20 : 20 + n])
    mat = gltf["materials"][0]
    assert mat["normalTexture"] == {"index": 2} and mat["occlusionTexture"] == {"index": 1}
    prim = gltf["meshes"][0]["primitives"][0]
    tangent = gltf["accessors"][prim["attributes"]["TANGENT"]]
    assert tangent["type"] == "VEC4" and tangent["count"] == 3
    assert len(gltf["images"]) == len(gltf["textures"]) == 3

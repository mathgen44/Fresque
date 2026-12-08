"""Opérations PyTorch pures qui remplacent les extensions CUDA de TRELLIS.2."""

import pytest

torch = pytest.importorskip("torch")

from fresque.trellis2.modules.sparse import SparseTensor  # noqa: E402
from fresque.trellis2.modules.sparse.conv.conv import SparseConv3d  # noqa: E402


def _random_sparse(n_vox=300, size=12, batch=2, ch=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    coords = set()
    while len(coords) < n_vox:
        b = int(torch.randint(batch, (1,), generator=g))
        x, y, z = (int(v) for v in torch.randint(size, (3,), generator=g))
        coords.add((b, x, y, z))
    coords = torch.tensor(sorted(coords), dtype=torch.int32)
    feats = torch.randn(coords.shape[0], ch, generator=g)
    return coords, feats


@pytest.mark.parametrize("dilation", [1, 2])
def test_submanifold_conv_matches_dense_conv3d(dilation):
    coords, feats = _random_sparse()
    conv = SparseConv3d(5, 7, 3, dilation=dilation)
    torch.nn.init.normal_(conv.bias)
    x = SparseTensor(feats, coords)
    out = conv(x).feats

    size = int(coords[:, 1:].max()) + 1
    dense = torch.zeros(2, 5, size, size, size)
    b, i, j, k = coords.long().unbind(1)
    dense[b, :, i, j, k] = feats
    ref = torch.nn.functional.conv3d(
        dense, conv.weight.permute(0, 4, 1, 2, 3), conv.bias, padding=dilation, dilation=dilation
    )
    ref = ref[b, :, i, j, k]
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_neighbor_cache_is_reused():
    coords, feats = _random_sparse()
    x = SparseTensor(feats, coords)
    conv = SparseConv3d(5, 5, 3)
    out = conv(x)
    nbr = x.get_spatial_cache("SubMConv3d_neighbor_cache_3x3x3_dilation(1, 1, 1)")
    assert nbr is not None and nbr.shape == (27, coords.shape[0])
    # la sortie partage le cache : la convolution suivante ne recalcule rien
    assert out.get_spatial_cache("SubMConv3d_neighbor_cache_3x3x3_dilation(1, 1, 1)") is nbr


# --- voxels.py ---

from fresque.trellis2.voxels import SparseIndex, flexible_dual_grid_to_mesh, sample_trilinear  # noqa: E402


def test_sparse_index_lookup():
    coords = torch.tensor([[0, 0, 0], [3, 1, 2], [5, 5, 5]])
    idx = SparseIndex(coords)
    q = torch.tensor([[3, 1, 2], [5, 5, 5], [1, 1, 1], [-4, 0, 0], [99, 0, 0]])
    assert idx.lookup(q).tolist() == [1, 2, -1, -1, -1]


def test_trilinear_matches_dense_and_falls_back():
    g = torch.Generator().manual_seed(1)
    coords = torch.stack(torch.meshgrid(*(torch.arange(4),) * 3, indexing="ij"), -1).reshape(-1, 3)
    attrs = torch.rand(coords.shape[0], 2, generator=g)
    pts = torch.rand(50, 3, generator=g) * 3 + 0.5  # entre les centres (0,5 … 3,5)
    out = sample_trilinear(attrs, coords, pts)
    dense = attrs.reshape(4, 4, 4, 2).permute(3, 2, 1, 0)[None]  # grid_sample : (x, y, z) → W, H, D
    grid = ((pts - 0.5) / 3 * 2 - 1).view(1, 1, 1, -1, 3)
    ref = torch.nn.functional.grid_sample(dense, grid, align_corners=True)[0, :, 0, 0].t()
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    # un point hors de la grille prend la valeur du voxel actif le plus proche
    far = sample_trilinear(attrs, coords, torch.tensor([[4.9, 0.5, 0.5]]))
    torch.testing.assert_close(far[0], attrs[(coords == torch.tensor([3, 0, 0])).all(1)][0])


def test_dual_grid_cube_is_closed():
    # 2×2×2 voxels dont les arêtes intérieures coupent la surface : un cube fermé.
    coords = torch.stack(torch.meshgrid(*(torch.arange(2),) * 3, indexing="ij"), -1).reshape(-1, 3)
    dual = torch.full((8, 3), 0.5)
    flags = torch.zeros(8, 3, dtype=torch.bool)
    flags[(coords == 0).all(1)] = True  # le voxel (0,0,0) porte les trois arêtes partagées
    v, f = flexible_dual_grid_to_mesh(coords, dual, flags, None, grid_size=2)
    assert f.shape == (6, 3)  # trois quadrilatères
    assert v.shape == (8, 3)


# --- export.py ---

from fresque.trellis2.export import rasterize_uv, write_glb  # noqa: E402


def test_rasterize_uv_covers_triangle():
    uv = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    faces = torch.tensor([[0, 1, 2]])
    fid, bary = rasterize_uv(uv, faces, 64)
    covered = (fid == 0).float().mean().item()
    assert 0.45 < covered < 0.55
    torch.testing.assert_close(bary[fid == 0].sum(-1), torch.ones(int((fid == 0).sum())))


def test_write_glb_is_valid(tmp_path):
    import json
    import struct

    import numpy as np

    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    path = tmp_path / "t.glb"
    write_glb(
        path,
        pos,
        np.tile([0, 0, 1], (3, 1)),
        pos[:, :2],
        np.array([[0, 1, 2]]),
        np.zeros((4, 4, 4), np.uint8),
        np.zeros((4, 4, 3), np.uint8),
    )
    data = path.read_bytes()
    magic, version, total = struct.unpack("<III", data[:12])
    assert (magic, version, total) == (0x46546C67, 2, len(data))
    n = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20 : 20 + n])
    assert gltf["materials"][0]["alphaMode"] == "OPAQUE"
    assert gltf["accessors"][0]["max"] == [1.0, 1.0, 0.0]

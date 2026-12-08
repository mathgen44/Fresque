"""Convolution 3D creuse « submanifold » en PyTorch pur (Fresque).

Remplace les backends compilés de TRELLIS.2 (flex_gemm, spconv, torchsparse).
Les sorties sont calculées aux mêmes positions que les entrées :

    out[p] = bias + sum_k W[k] · in[p + (k - centre) * dilatation]

C'est la convention d'une ``conv3d`` dense sur une grille [B, C, X, Y, Z]
dont les coordonnées sont (b, x, y, z). Les poids sont rangés comme dans les
checkpoints TRELLIS.2 : (Cout, Kx, Ky, Kz, Cin).

Les voisins sont trouvés par recherche dichotomique (``searchsorted``) dans
les clés linéarisées et triées des voxels, puis mis en cache sur le tenseur
creux : toutes les convolutions d'un même niveau les réutilisent. Le calcul
se fait par blocs de lignes (im2col borné), pour garder la mémoire sous
contrôle même avec plusieurs millions de voxels.
"""

import math

import torch
import torch.nn as nn

from .. import SparseTensor

# Taille maximale (en éléments) du tampon im2col d'un bloc.
_IM2COL_ELEMS = 1 << 27  # 128 Mi éléments, soit 256 Mio en fp16


def _linear_keys(coords: torch.Tensor, dims: torch.Tensor) -> torch.Tensor:
    """Clé int64 unique de chaque coordonnée (b, x, y, z), décalée d'une marge."""
    c = coords.long()
    return ((c[:, 0] * dims[0] + c[:, 1]) * dims[1] + c[:, 2]) * dims[2] + c[:, 3]


@torch.no_grad()
def neighbor_map(coords: torch.Tensor, kernel_size, dilation) -> torch.Tensor:
    """Indices des voisins de chaque voxel : [K, N] int32, -1 si absent.

    K = Kx * Ky * Kz, dans l'ordre des poids (x lent, z rapide).
    """
    kx, ky, kz = kernel_size
    dx, dy, dz = dilation
    margin = torch.tensor([(kx // 2) * dx, (ky // 2) * dy, (kz // 2) * dz], device=coords.device)
    span = coords[:, 1:].long().amax(dim=0) + 1
    dims = span + 2 * margin  # taille de la grille élargie en x, y, z
    base = coords.long().clone()
    base[:, 1:] += margin
    keys = _linear_keys(base, dims)
    sorted_keys, order = torch.sort(keys)
    n = coords.shape[0]
    out = torch.empty((kx * ky * kz, n), dtype=torch.int32, device=coords.device)
    idx = 0
    for i in range(kx):
        for j in range(ky):
            for k in range(kz):
                off = torch.tensor(
                    [0, (i - kx // 2) * dx, (j - ky // 2) * dy, (k - kz // 2) * dz],
                    device=coords.device,
                )
                q = _linear_keys(base + off, dims)
                pos = torch.searchsorted(sorted_keys, q).clamp_(max=n - 1)
                found = sorted_keys[pos] == q
                out[idx] = torch.where(found, order[pos], -1).to(torch.int32)
                idx += 1
    return out


def submanifold_conv3d(feats, nbr, weight, bias):
    """Applique la convolution à partir de la carte de voisins.

    feats : [N, Ci] ; nbr : [K, N] ; weight : [Co, Kx, Ky, Kz, Ci].
    """
    n, ci = feats.shape
    co = weight.shape[0]
    k = nbr.shape[0]
    w = weight.reshape(co, k * ci).t()  # [K*Ci, Co]
    padded = torch.cat([feats, feats.new_zeros(1, ci)], dim=0)  # ligne N = zéros
    nbr_t = nbr.t()  # [N, K]
    out = feats.new_empty(n, co)
    chunk = max(1, _IM2COL_ELEMS // (k * ci))
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        idx = nbr_t[s:e].long()
        idx = torch.where(idx < 0, n, idx)
        cols = padded[idx.reshape(-1)].reshape(e - s, k * ci)
        out[s:e] = torch.addmm(bias, cols, w) if bias is not None else cols @ w
    return out


class SparseConv3d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        dilation=1,
        padding=None,
        bias=True,
        indice_key=None,
    ):
        super().__init__()
        assert stride == 1 and padding is None, (
            "Fresque : seule la convolution submanifold (stride 1) est prise en charge"
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (
            tuple(kernel_size) if isinstance(kernel_size, (list, tuple)) else (kernel_size,) * 3
        )
        self.dilation = tuple(dilation) if isinstance(dilation, (list, tuple)) else (dilation,) * 3
        self.weight = nn.Parameter(torch.empty((out_channels, *self.kernel_size, in_channels)))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: SparseTensor) -> SparseTensor:
        kx, ky, kz = self.kernel_size
        key = f"SubMConv3d_neighbor_cache_{kz}x{ky}x{kx}_dilation{self.dilation}"
        nbr = x.get_spatial_cache(key)
        if nbr is None:
            nbr = neighbor_map(x.coords, self.kernel_size, self.dilation)
            x.register_spatial_cache(key, nbr)
        feats = x.feats
        w = self.weight.to(feats.dtype)
        b = self.bias.to(feats.dtype) if self.bias is not None else None
        return x.replace(submanifold_conv3d(feats, nbr, w, b))


class SparseInverseConv3d(nn.Module):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("SparseInverseConv3d n'est pas utilisé par TRELLIS.2")

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modifié pour Fresque : réduit à l'évaluation PyTorch du rig MHR (Momentum Human Rig)
# depuis ses fichiers convertis (rig.npz, lod1.npz), d'après mhr/_torch_rig.py,
# mhr/_model.py, mhr/io.py et mhr/utils.py de facebookresearch/MHR.
"""Modèle de corps MHR : forme (45 coefficients), paramètres du modèle (pose, échelles)
→ sommets du maillage et état du squelette. Unités : centimètres."""

from __future__ import annotations

import hashlib
import io
import logging
import zipfile
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger("fresque.body")

PARAMETERS_PER_JOINT = 7
NUM_IDENTITY = 45
NUM_EXPRESSION = 72
RELEASE = "https://github.com/facebookresearch/MHR/releases/download/v1.2.2/"
ASSETS = (  # archive, empreinte SHA-256, fichier extrait
    ("mhr-assets-v1-common.zip",
     "e8fa874ccdaa12a87ee830d5aac84581c68bde6dceb919836d75c39671c05724", "rig.npz"),
    ("mhr-assets-v1-lod1.zip",
     "2ce8cb91de90873ec80813a0c587344738496819ba3f09fefbc5393c40dc6e2e", "lod1.npz"),
)


def ensure_assets(directory: Path) -> Path:
    """Télécharge (une fois) les fichiers convertis de MHR dans `directory`."""
    import httpx

    directory.mkdir(parents=True, exist_ok=True)
    for archive, digest, name in ASSETS:
        if (directory / name).is_file():
            continue
        log.info("téléchargement de %s", archive)
        with httpx.Client(follow_redirects=True, timeout=300) as client:
            r = client.get(RELEASE + archive)
            r.raise_for_status()
            data = r.content
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"{archive} : empreinte inattendue, fichier rejeté")
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for member in (name, "LICENSE.txt"):
                tmp = directory / (member + ".part")
                tmp.write_bytes(zf.read(member))
                tmp.replace(directory / member)
    return directory


def _quat_mul(q1, q2):
    x1, y1, z1, w1 = q1.unbind(-1)
    x2, y2, z2, w2 = q2.unbind(-1)
    return torch.stack((
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ), dim=-1)


def _rotate(q, v):
    q = torch.nn.functional.normalize(q, dim=-1)
    axis, scalar = q[..., :3], q[..., 3:]
    c = torch.cross(axis, v, dim=-1)
    return v + 2 * (scalar * c + torch.cross(axis, c, dim=-1))


def _euler_xyz_to_quat(e):
    roll, pitch, yaw = e.unbind(-1)
    cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
    return torch.stack((
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ), dim=-1)


def _state_mul(a, b):
    """Composition d'états (translation, quaternion, échelle)."""
    while a.ndim < b.ndim:
        a = a.unsqueeze(0)
    while b.ndim < a.ndim:
        b = b.unsqueeze(0)
    a, b = torch.broadcast_tensors(a, b)
    qa = torch.nn.functional.normalize(a[..., 3:7], dim=-1)
    qb = torch.nn.functional.normalize(b[..., 3:7], dim=-1)
    return torch.cat((a[..., :3] + a[..., 7:] * _rotate(qa, b[..., :3]),
                      _quat_mul(qa, qb), a[..., 7:] * b[..., 7:]), dim=-1)


def euler_xyz_from_6d(x):
    """Représentation 6D (deux premières colonnes) → angles d'Euler XYZ du rig."""
    a = torch.nn.functional.normalize(x[..., :3], dim=-1)
    z = torch.nn.functional.normalize(torch.cross(a, x[..., 3:], dim=-1), dim=-1)
    y = torch.cross(z, a, dim=-1)
    m = torch.stack([a, y, z], dim=-1)
    sy = torch.sqrt(m[..., 0, 0] ** 2 + m[..., 1, 0] ** 2)
    singular = (sy < 1e-6).to(m.dtype)
    ex = torch.atan2(m[..., 2, 1], m[..., 2, 2])
    exs = torch.atan2(-m[..., 1, 2], m[..., 1, 1])
    ey = torch.atan2(-m[..., 2, 0], sy)
    ez = torch.atan2(m[..., 1, 0], m[..., 0, 0])
    return torch.stack([ex * (1 - singular) + exs * singular, ey,
                        ez * (1 - singular)], dim=-1)


def six_d_from_euler_xyz(r):
    """Angles d'Euler XYZ → représentation 6D (deux premières colonnes)."""
    c, s = torch.cos(r), torch.sin(r)
    cx, cy, cz = c.unbind(-1)
    sx, sy, sz = s.unbind(-1)
    col0 = torch.stack([cy * cz, cy * sz, -sy], dim=-1)
    col1 = torch.stack([-cx * sz + sx * sy * cz, cx * cz + sx * sy * sz, sx * cy], dim=-1)
    return torch.cat([col0, col1], dim=-1)


class MHR(torch.nn.Module):
    """Rig MHR (niveau de détail 1) avec correctifs de pose."""

    def __init__(self, directory: Path):
        super().__init__()
        directory = ensure_assets(Path(directory))
        with np.load(directory / "rig.npz") as rig, np.load(directory / "lod1.npz") as lod:
            t = lambda a, dt=torch.float32: torch.from_numpy(np.array(a)).to(dt)  # noqa: E731
            self.register_buffer("offsets", t(rig["joint_offsets"]))
            self.register_buffer("prerotations", t(rig["joint_prerotations"]))
            self.register_buffer("fk", t(rig["fk_indices"], torch.int64))
            self.fk_sizes = [int(v) for v in rig["fk_sizes"]]
            self.register_buffer("transform", t(rig["parameter_transform"]))
            self.register_buffer("inverse_bind", t(rig["inverse_bind_pose"]))
            self.register_buffer("base_shape", t(lod["base_shape"]))
            self.register_buffer("shape_vectors", t(lod["shape_vectors"]))
            self.register_buffer("faces", t(lod["faces"], torch.int64))
            idx, w = t(lod["skin_indices"], torch.int64), t(lod["skin_weights"])
            keep = w.flatten() > 1e-5
            self.register_buffer("skin_joint", idx.flatten()[keep])
            self.register_buffer("skin_weight", w.flatten()[keep])
            verts = torch.arange(idx.shape[0])[:, None].expand_as(idx).reshape(-1)
            self.register_buffer("skin_vertex", verts[keep])
            # Correctifs de pose : 6D des articulations → 3000 activations (creuses) →
            # déplacements des sommets.
            mask = torch.from_numpy(rig["posedirs_sparse_mask"])
            dense = torch.zeros(mask.shape)
            sparse_idx = torch.from_numpy(rig["0.sparse_indices"])
            dense[sparse_idx[0], sparse_idx[1]] = torch.from_numpy(rig["0.sparse_weight"])
            self.register_buffer("corr_in", dense)  # 3000 × 750
            comps = lod["corrective_blendshapes"]  # 3000 × V × 3
            self.register_buffer("corr_out", torch.from_numpy(
                comps.reshape(comps.shape[0], -1)).to(torch.float16))  # 3000 × 3V
        self.num_vertices = self.base_shape.shape[0]

    def skeleton(self, joint_params):
        jp = joint_params.reshape(joint_params.shape[0], -1, PARAMETERS_PER_JOINT)
        local = torch.cat((
            jp[..., :3] + self.offsets,
            _quat_mul(self.prerotations.expand(jp.shape[0], -1, -1),
                      _euler_xyz_to_quat(jp[..., 3:6])),
            torch.exp(0.6931471824645996 * jp[..., 6:]),
        ), dim=-1)
        dtype = local.dtype
        state = local.double()
        for pair in self.fk.split(self.fk_sizes, dim=1):
            child, parent = pair[0], pair[1]
            combined = _state_mul(state.index_select(-2, parent),
                                  state.index_select(-2, child))
            state = state.index_copy(-2, child, combined)
        return state.to(dtype)

    def correctives(self, joint_params):
        jp = joint_params.reshape(joint_params.shape[0], -1, PARAMETERS_PER_JOINT)
        feat = six_d_from_euler_xyz(jp[:, 2:, 3:6])
        feat = feat.clone()
        feat[..., 0] -= 1
        feat[..., 4] -= 1
        h = torch.relu(feat.flatten(1) @ self.corr_in.T)
        out = h.to(self.corr_out.dtype) @ self.corr_out
        return out.float().reshape(joint_params.shape[0], -1, 3)

    def forward(self, identity, model_params, expression=None):
        """identity : B × 45 ; model_params : B × 204 ; expression : B × 72 ou None.
        Renvoie (sommets B × V × 3, état du squelette B × J × 8), en centimètres."""
        b = model_params.shape[0]
        if expression is None:
            expression = model_params.new_zeros(b, NUM_EXPRESSION)
        coeffs = torch.cat([identity.expand(b, -1), expression], dim=1)
        rest = self.base_shape + torch.einsum("nvd,bn->bvd", self.shape_vectors, coeffs)
        padded = torch.cat([model_params, model_params.new_zeros(
            b, self.transform.shape[1] - model_params.shape[1])], dim=1)
        joint_params = padded @ self.transform.T
        state = self.skeleton(joint_params)
        rest = rest + self.correctives(joint_params)
        joint = _state_mul(state, self.inverse_bind)
        js = joint.index_select(-2, self.skin_joint)
        pts = rest.index_select(-2, self.skin_vertex)
        moved = js[..., :3] + _rotate(js[..., 3:7], js[..., 7:] * pts)
        verts = torch.zeros_like(rest).index_add(
            -2, self.skin_vertex, moved * self.skin_weight[:, None])
        return verts, state

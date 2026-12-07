# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Dérivé de SAM 3D Body (facebookresearch/sam-3d-body), distribué sous la SAM License
# (voir LICENSE-SAM.txt dans ce dossier). Modifié pour Fresque : inférence du corps
# seul (sans décodeur des mains, détecteur ni entraînement), encodeur DINOv3 de
# `transformers`, rig MHR en PyTorch pur (mhr.py), découpe en NumPy/OpenCV.
"""Estimation du corps humain en 3D (forme, proportions, pose, caméra) d'après une
photo, avec SAM 3D Body (encodeur DINOv3 ViT-H+/16, décodeur à invites, rig MHR)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mhr import MHR, euler_xyz_from_6d

IMAGE_SIZE = 512
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PADDING = 1.25
DIM = 1024
NUM_KEYPOINTS = 70
PELVIS = (9, 10)
NUM_SHAPE, NUM_SCALE, NUM_HAND, NUM_FACE, BODY_CONT = 45, 28, 54, 72, 260
NPOSE = 6 + BODY_CONT + NUM_SHAPE + NUM_SCALE + 2 * NUM_HAND + NUM_FACE  # 519

# fmt: off
ROT3 = [(0, 2, 4), (6, 8, 10), (12, 13, 14), (15, 16, 17), (18, 19, 20), (21, 22, 23),
        (24, 25, 26), (27, 28, 29), (34, 35, 36), (37, 38, 39), (44, 45, 46), (53, 54, 55),
        (64, 65, 66), (85, 69, 73), (86, 70, 79), (87, 71, 82), (88, 72, 76), (91, 92, 93),
        (112, 96, 100), (113, 97, 106), (114, 98, 109), (115, 99, 103), (130, 131, 132)]
ROT1 = [1, 3, 5, 7, 9, 11, 30, 31, 32, 33, 40, 41, 42, 43, 47, 48, 49, 50, 51, 52, 56, 57,
        58, 59, 60, 61, 62, 63, 67, 68, 74, 75, 77, 78, 80, 81, 83, 84, 89, 90, 94, 95, 101,
        102, 104, 105, 107, 108, 110, 111, 116, 117, 118, 119, 120, 121, 122, 123]
TRANS1 = [124, 125, 126, 127, 128, 129]
HAND_PARAMS = list(range(62, 116))  # paramètres des mains dans la pose du corps
HAND_DOFS = [3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 2, 3, 1, 1]
# fmt: on


def body_params_from_cont(cont):
    """Pose continue (260) → paramètres du rig (133 angles et translations)."""
    n3 = len(ROT3) * 3
    n1 = len(ROT1)
    c3 = cont[..., : 2 * n3].unflatten(-1, (-1, 6))
    c1 = cont[..., 2 * n3: 2 * n3 + 2 * n1].unflatten(-1, (-1, 2))
    out = cont.new_zeros(*cont.shape[:-1], 133)
    out[..., torch.tensor(ROT3).flatten()] = euler_xyz_from_6d(c3).flatten(-2)
    out[..., ROT1] = torch.atan2(c1[..., 0], c1[..., 1])
    out[..., TRANS1] = cont[..., 2 * n3 + 2 * n1:]
    return out


def hand_params_from_cont(cont):
    """Pose continue d'une main (54) → 27 paramètres du rig."""
    three = torch.cat([torch.full((2 * k,), k == 3) for k in HAND_DOFS])
    one = torch.cat([torch.full((2 * k,), k in (1, 2)) for k in HAND_DOFS])
    m3 = torch.cat([torch.full((k,), k == 3) for k in HAND_DOFS])
    m1 = torch.cat([torch.full((k,), k in (1, 2)) for k in HAND_DOFS])
    out = cont.new_zeros(*cont.shape[:-1], 27)
    out[..., m3] = euler_xyz_from_6d(cont[..., three].unflatten(-1, (-1, 6))).flatten(-2)
    c1 = cont[..., one].unflatten(-1, (-1, 2))
    out[..., m1] = torch.atan2(c1[..., 0], c1[..., 1])
    return out


def rot6d_to_rotmat(x):
    x = x.reshape(-1, 2, 3).permute(0, 2, 1)
    b1 = F.normalize(x[:, :, 0], dim=-1)
    a2 = x[:, :, 1]
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack((b1, b2, torch.linalg.cross(b1, b2)), dim=-1)


def global_rot_from_rotmat(r):
    """Angles du rig pour la rotation globale, dans l'ordre de SAM 3D Body (z, y, x
    d'une décomposition R = Rz·Ry·Rx)."""
    z = torch.atan2(r[:, 1, 0], r[:, 0, 0])
    y = torch.asin((-r[:, 2, 0]).clamp(-1, 1))
    x = torch.atan2(r[:, 2, 1], r[:, 2, 2])
    return torch.stack([z, y, x], dim=-1)


# --------------------------------------------------------------------- modules


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class FFN(nn.Module):
    """Couches : [Linear + activation] × (n-1), Linear."""

    def __init__(self, dims, hidden, out=None, num_fcs=2, act=nn.ReLU):
        super().__init__()
        layers, c = [], dims
        for _ in range(num_fcs - 1):
            layers.append(nn.Sequential(nn.Linear(c, hidden), act(), nn.Dropout(0.0)))
            c = hidden
        layers.append(nn.Linear(c, out or dims))
        layers.append(nn.Dropout(0.0))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class Attention(nn.Module):
    def __init__(self, dims, heads, q_dims, kv_dims):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(q_dims, dims)
        self.k_proj = nn.Linear(kv_dims, dims)
        self.v_proj = nn.Linear(kv_dims, dims)
        self.proj = nn.Linear(dims, q_dims)

    def forward(self, q, k, v):
        b, n, _ = q.shape

        def split(x):
            return x.reshape(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)

        x = F.scaled_dot_product_attention(split(self.q_proj(q)), split(self.k_proj(k)),
                                           split(self.v_proj(v)))
        return self.proj(x.transpose(1, 2).reshape(b, n, -1))


class DecoderLayer(nn.Module):
    """Couche du décodeur : auto-attention des jetons, attention croisée vers l'image,
    MLP ; encodages de position ré-ajoutés à chaque couche (sauf la première pour
    l'auto-attention)."""

    def __init__(self, dims, context, heads=8, head_dims=64, mlp=1024, first=False):
        super().__init__()
        self.first = first
        self.ln_pe_1 = nn.LayerNorm(dims, eps=1e-6)
        self.ln_pe_2 = nn.LayerNorm(context, eps=1e-6)
        self.ln1 = nn.LayerNorm(dims, eps=1e-6)
        self.self_attn = Attention(heads * head_dims, heads, dims, dims)
        self.ln2_1 = nn.LayerNorm(dims, eps=1e-6)
        self.ln2_2 = nn.LayerNorm(context, eps=1e-6)
        self.cross_attn = Attention(heads * head_dims, heads, dims, context)
        self.ln3 = nn.LayerNorm(dims, eps=1e-6)
        self.ffn = FFN(dims, mlp, act=nn.GELU)

    def forward(self, x, ctx, x_pe, ctx_pe):
        x_pe = self.ln_pe_1(x_pe)
        ctx_pe = self.ln_pe_2(ctx_pe)
        h = self.ln1(x)
        q = h if self.first else h + x_pe
        x = x + self.self_attn(q, q, h)
        x = x + self.cross_attn(self.ln2_1(x) + x_pe, self.ln2_2(ctx) + ctx_pe,
                                self.ln2_2(ctx))
        return x + self.ffn(self.ln3(x))


class Decoder(nn.Module):
    def __init__(self, dims=DIM, context=1280, depth=6):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(dims, context, first=(i == 0)) for i in range(depth)])
        self.norm_final = nn.LayerNorm(dims, eps=1e-6)


class RandomPE(nn.Module):
    def __init__(self, feats):
        super().__init__()
        self.register_buffer("positional_encoding_gaussian_matrix", torch.zeros(2, feats))

    def encode(self, coords):
        c = (2 * coords - 1) @ self.positional_encoding_gaussian_matrix
        c = 2 * math.pi * c
        return torch.cat([torch.sin(c), torch.cos(c)], dim=-1)

    def dense(self, h, w):
        dev = self.positional_encoding_gaussian_matrix.device
        grid = torch.ones((h, w), device=dev)
        y = (grid.cumsum(0) - 0.5) / h
        x = (grid.cumsum(1) - 0.5) / w
        return self.encode(torch.stack([x, y], dim=-1)).permute(2, 0, 1)[None]


class PromptEncoder(nn.Module):
    def __init__(self, dims=1280):
        super().__init__()
        self.pe_layer = RandomPE(dims // 2)
        self.point_embeddings = nn.ModuleList(
            [nn.Embedding(1, dims) for _ in range(NUM_KEYPOINTS)])
        self.not_a_point_embed = nn.Embedding(1, dims)
        self.invalid_point_embed = nn.Embedding(1, dims)
        c = 256
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, c // 64, 2, 2), LayerNorm2d(c // 64), nn.GELU(),
            nn.Conv2d(c // 64, c // 16, 2, 2), LayerNorm2d(c // 16), nn.GELU(),
            nn.Conv2d(c // 16, c // 4, 2, 2), LayerNorm2d(c // 4), nn.GELU(),
            nn.Conv2d(c // 4, c, 2, 2), LayerNorm2d(c), nn.GELU(),
            nn.Conv2d(c, dims, 1))
        self.no_mask_embed = nn.Embedding(1, dims)


class CameraEncoder(nn.Module):
    """Ajoute aux caractéristiques de l'image les rayons de la caméra (encodage de
    Fourier) de chaque case."""

    def __init__(self, dims=1280, patch=16):
        super().__init__()
        self.patch = patch
        self.conv = nn.Conv2d(dims + 99, dims, 1, bias=False)
        self.norm = LayerNorm2d(dims)

    def forward(self, emb, rays):
        b, _, h, w = emb.shape
        rays = F.interpolate(rays, scale_factor=1 / self.patch, mode="bilinear",
                             align_corners=False, antialias=True)
        rays = rays.permute(0, 2, 3, 1)
        pos = torch.cat([rays, torch.ones_like(rays[..., :1])], dim=-1).reshape(b, -1, 3)
        freqs = torch.linspace(1.0, 32.0, 16, device=pos.device)
        f = (pos[..., None] * freqs).reshape(b, h * w, -1)
        enc = torch.cat([pos, torch.sin(math.pi * f), torch.cos(math.pi * f)], dim=-1)
        enc = enc.reshape(b, h, w, -1).permute(0, 3, 1, 2)
        return self.norm(self.conv(torch.cat([emb, enc], dim=1)))


class PoseHead(nn.Module):
    """Jeton de pose → paramètres du rig MHR, sommets et 70 points-clés."""

    def __init__(self, mhr: MHR):
        super().__init__()
        self.proj = FFN(DIM, DIM, NPOSE)
        self.mhr = [mhr]  # partagé, hors du state_dict
        self.scale_mean = nn.Parameter(torch.zeros(68), requires_grad=False)
        self.scale_comps = nn.Parameter(torch.zeros(28, 68), requires_grad=False)
        self.hand_pose_mean = nn.Parameter(torch.zeros(54), requires_grad=False)
        self.hand_pose_comps = nn.Parameter(torch.eye(54), requires_grad=False)
        self.hand_joint_idxs_left = nn.Parameter(torch.zeros(27).long(), requires_grad=False)
        self.hand_joint_idxs_right = nn.Parameter(torch.zeros(27).long(), requires_grad=False)
        self.keypoint_mapping = nn.Parameter(torch.zeros(308, 18439 + 127),
                                             requires_grad=False)

    def model_params(self, global_rot, body_pose, hand, scale, global_trans=None):
        """Paramètres du rig (B × 204) : translation, rotation globale, pose du corps
        (130), mains, échelles (68)."""
        b = body_pose.shape[0]
        if global_trans is None:
            global_trans = body_pose.new_zeros(b, 3)
        full = torch.cat([global_trans * 10, global_rot, body_pose[..., :130]], dim=1)
        if hand is not None:
            left, right = hand.split(NUM_HAND, dim=1)
            full = full.clone()
            for h, idx in ((left, self.hand_joint_idxs_left),
                           (right, self.hand_joint_idxs_right)):
                full[:, idx] = hand_params_from_cont(
                    self.hand_pose_mean + h @ self.hand_pose_comps)
        scales = self.scale_mean + scale @ self.scale_comps
        return torch.cat([full, scales], dim=1)

    def mesh(self, shape, params, expression=None):
        """Sommets et articulations (mètres, repère du rig)."""
        verts, state = self.mhr[0](shape, params, expression)
        return verts / 100, state[..., :3] / 100

    def forward(self, token, init):
        pred = self.proj(token) + init
        c = 0
        rot6d = pred[:, c:c + 6]
        c += 6
        cont = pred[:, c:c + BODY_CONT]
        c += BODY_CONT
        shape = pred[:, c:c + NUM_SHAPE]
        c += NUM_SHAPE
        scale = pred[:, c:c + NUM_SCALE]
        c += NUM_SCALE
        hand = pred[:, c:c + 2 * NUM_HAND]
        global_rot = global_rot_from_rotmat(rot6d_to_rotmat(rot6d))
        body = body_params_from_cont(cont)
        body[:, HAND_PARAMS] = 0
        body[:, -3:] = 0  # mâchoire
        params = self.model_params(global_rot, body, hand, scale)
        verts, joints = self.mesh(shape, params)
        kp = (self.keypoint_mapping @ torch.cat([verts, joints], dim=1)
              .permute(1, 0, 2).flatten(1)).reshape(-1, verts.shape[0], 3).permute(1, 0, 2)
        kp = kp[:, :NUM_KEYPOINTS].clone()
        verts = verts.clone()
        verts[..., 1:] *= -1  # repère caméra
        kp[..., 1:] *= -1
        return {"pose_raw": torch.cat([rot6d, cont], dim=1), "global_rot": global_rot,
                "body_pose": body, "shape": shape, "scale": scale, "hand": hand,
                "model_params": params, "keypoints_3d": kp, "vertices": verts}


class CameraHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = FFN(DIM, DIM, 3)

    def forward(self, token, init):
        return self.proj(token) + init


# --------------------------------------------------------------------- modèle


@dataclass
class Crop:
    matrix: np.ndarray  # 2 × 3, image → découpe
    center: np.ndarray  # (x, y) dans l'image
    size: float  # côté de la boîte (après rapport fixé)
    image_size: tuple[int, int]  # (largeur, hauteur)
    focal: float
    principal: tuple[float, float]


def make_crop(width, height, box, focal=None):
    """Boîte (x0, y0, x1, y1) → découpe carrée de la personne (marge 1,25, rapport
    0,75 puis 1)."""
    x0, y0, x1, y1 = box
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2], np.float32)
    w, h = (x1 - x0) * PADDING, (y1 - y0) * PADDING
    w, h = (w, w / 0.75) if w > h * 0.75 else (h * 0.75, h)
    size = max(w, h)  # rapport 1
    s = IMAGE_SIZE / size
    m = np.array([[s, 0, IMAGE_SIZE / 2 - s * center[0]],
                  [0, s, IMAGE_SIZE / 2 - s * center[1]]], np.float32)
    f = focal or math.hypot(width, height)
    return Crop(m, center, float(size), (width, height), float(f), (width / 2, height / 2))


class SAM3DBody(nn.Module):
    def __init__(self, mhr: MHR):
        super().__init__()
        from transformers import DINOv3ViTConfig, DINOv3ViTModel

        cfg = DINOv3ViTConfig(hidden_size=1280, num_hidden_layers=32, num_attention_heads=20,
                              intermediate_size=5120, num_register_tokens=4, patch_size=16,
                              rope_theta=100.0, layer_norm_eps=1e-5, use_gated_mlp=True,
                              hidden_act="silu", key_bias=False)
        self.backbone = DINOv3ViTModel(cfg)
        self.head_pose = PoseHead(mhr)
        self.init_pose = nn.Embedding(1, NPOSE)
        self.head_camera = CameraHead()
        self.init_camera = nn.Embedding(1, 3)
        self.init_to_token_mhr = nn.Linear(NPOSE + 3 + 3, DIM)
        self.prev_to_token_mhr = nn.Linear(NPOSE + 3, DIM)
        self.prompt_encoder = PromptEncoder()
        self.prompt_to_token = nn.Linear(1280, DIM)
        self.decoder = Decoder()
        self.ray_cond_emb = CameraEncoder()
        self.keypoint_embedding = nn.Embedding(NUM_KEYPOINTS, DIM)
        self.hand_box_embedding = nn.Embedding(2, DIM)
        self.keypoint_posemb_linear = FFN(2, DIM, DIM)
        self.keypoint_feat_linear = nn.Linear(1280, DIM)
        self.keypoint3d_embedding = nn.Embedding(NUM_KEYPOINTS, DIM)
        self.keypoint3d_posemb_linear = FFN(3, DIM, DIM)

    @staticmethod
    def convert_state_dict(sd):
        """Clés du checkpoint officiel → clés de ce module (DINOv3 de `transformers`)."""
        out = {}
        for k, v in sd.items():
            if k.startswith("backbone.encoder."):
                k = k[len("backbone.encoder."):]
                if k in ("cls_token", "storage_tokens"):
                    out["backbone.embeddings." + {"cls_token": "cls_token",
                                                  "storage_tokens": "register_tokens"}[k]] = v
                elif k.startswith("patch_embed.proj."):
                    out["backbone.embeddings.patch_embeddings." + k.split(".")[-1]] = v
                elif k.startswith("norm."):
                    out["backbone." + k] = v
                elif k.startswith("blocks."):
                    _, i, rest = k.split(".", 2)
                    p = f"backbone.model.layer.{i}."
                    if rest.startswith("attn.qkv."):
                        if rest.endswith("bias_mask"):
                            continue
                        q, kk, vv = v.chunk(3)
                        kind = rest.split(".")[-1]
                        out[p + f"attention.q_proj.{kind}"] = q
                        out[p + f"attention.v_proj.{kind}"] = vv
                        if kind == "weight":
                            out[p + "attention.k_proj.weight"] = kk
                    elif rest.startswith("attn.proj."):
                        out[p + "attention.o_proj." + rest.split(".")[-1]] = v
                    elif rest.startswith("ls1."):
                        out[p + "layer_scale1.lambda1"] = v
                    elif rest.startswith("ls2."):
                        out[p + "layer_scale2.lambda1"] = v
                    elif rest.startswith("mlp."):
                        name = {"w1": "gate_proj", "w2": "up_proj", "w3": "down_proj"}
                        _, w, kind = rest.split(".")
                        out[p + f"mlp.{name[w]}.{kind}"] = v
                    else:  # norm1, norm2
                        out[p + rest] = v
                continue
            out[k] = v
        return out

    # ------------------------------------------------------------- inférence

    def _rays(self, crop: Crop, device):
        m = crop.matrix
        ys, xs = torch.meshgrid(torch.arange(IMAGE_SIZE, device=device, dtype=torch.float32),
                                torch.arange(IMAGE_SIZE, device=device, dtype=torch.float32),
                                indexing="ij")
        x = (xs / m[0, 0] - m[0, 2] / m[0, 0] - crop.principal[0]) / crop.focal
        y = (ys / m[1, 1] - m[1, 2] / m[1, 1] - crop.principal[1]) / crop.focal
        return torch.stack([x, y])[None]

    def _project(self, points, cam, crop: Crop):
        """Caméra prédite (s, tx, ty) → translation et projection dans l'image."""
        cam = cam.clone()
        cam[:, [0, 2]] *= -1
        s, tx, ty = cam[:, 0], cam[:, 1], cam[:, 2]
        bs = crop.size * s + 1e-8
        tz = 2 * crop.focal / bs
        cx = 2 * (crop.center[0] - crop.image_size[0] / 2) / bs
        cy = 2 * (crop.center[1] - crop.image_size[1] / 2) / bs
        t = torch.stack([tx + cx, ty + cy, tz], dim=-1)
        p = points + t[:, None]
        uv = p[..., :2] / p[..., 2:] * crop.focal + p.new_tensor(crop.principal)
        return t, uv, p[..., 2]

    def _to_crop(self, uv, crop: Crop):
        m = uv.new_tensor(crop.matrix)
        return (uv @ m[:, :2].T + m[:, 2]) / IMAGE_SIZE - 0.5

    @torch.no_grad()
    def predict(self, image: np.ndarray, box, mask: np.ndarray | None = None, focal=None):
        """image : RGB uint8 H × W × 3 ; box : (x0, y0, x1, y1) ; mask : H × W (0/1)
        facultatif, la silhouette de la personne."""
        import cv2

        dev = self.init_pose.weight.device
        h, w = image.shape[:2]
        crop = make_crop(w, h, box, focal)
        img = cv2.warpAffine(image, crop.matrix, (IMAGE_SIZE, IMAGE_SIZE),
                             flags=cv2.INTER_LINEAR)
        x = torch.from_numpy(img).to(dev).permute(2, 0, 1)[None].float() / 255
        x = (x - x.new_tensor(MEAN)[:, None, None]) / x.new_tensor(STD)[:, None, None]
        bdt = self.backbone.embeddings.patch_embeddings.weight.dtype
        hidden = self.backbone(pixel_values=x.to(bdt)).last_hidden_state
        n = IMAGE_SIZE // 16
        emb = hidden[:, -n * n:].float().transpose(1, 2).reshape(1, -1, n, n)

        if mask is not None:
            mc = cv2.warpAffine(mask.astype(np.uint8), crop.matrix, (IMAGE_SIZE, IMAGE_SIZE),
                                flags=cv2.INTER_LINEAR)
            mt = torch.from_numpy(mc).to(dev).float()[None, None]
            emb = emb + self.prompt_encoder.mask_downscaling(mt)
        else:
            emb = emb + self.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1)
        return self._decode(emb, crop)

    def _decode(self, emb, crop: Crop):
        dev = emb.device
        cond = torch.tensor([[(crop.center[0] - crop.image_size[0] / 2) / crop.focal,
                              (crop.center[1] - crop.image_size[1] / 2) / crop.focal,
                              crop.size / crop.focal]], device=dev)
        init_pose = self.init_pose.weight
        init_cam = self.init_camera.weight
        init = torch.cat([init_pose, init_cam], dim=-1)
        token = self.init_to_token_mhr(torch.cat([cond, init], dim=-1))[:, None]
        prev = self.prev_to_token_mhr(init)[:, None]
        image_pe = self.prompt_encoder.pe_layer.dense(*emb.shape[-2:])
        emb = self.ray_cond_emb(emb, self._rays(crop, dev))
        prompt = self.prompt_to_token(self.prompt_encoder.invalid_point_embed.weight)[None]
        tokens = torch.cat([token, prev, prompt, self.hand_box_embedding.weight[None],
                            self.keypoint_embedding.weight[None],
                            self.keypoint3d_embedding.weight[None]], dim=1)
        aug = torch.zeros_like(tokens)
        aug[:, 1] = prev[:, 0]
        aug[:, 2] = prompt[:, 0]
        k2, k3 = 5, 5 + NUM_KEYPOINTS
        ctx = emb.flatten(2).transpose(1, 2)
        ctx_pe = image_pe.flatten(2).transpose(1, 2)
        layers = self.decoder.layers
        out = None
        for i, layer in enumerate(layers):
            tokens = layer(tokens, ctx, aug, ctx_pe)
            out = self._output(self.decoder.norm_final(tokens)[:, 0], init_pose, init_cam,
                               crop)
            if i == len(layers) - 1:
                break
            # Mise à jour des jetons des points-clés d'après la prédiction courante.
            kp2 = out["keypoints_2d_crop"]
            inside = ((kp2 + 0.5 >= 0) & (kp2 + 0.5 <= 1)).all(-1) & (out["depth"] >= 1e-5)
            valid = inside[..., None].float()
            aug = aug.clone()
            aug[:, k2:k2 + NUM_KEYPOINTS] = self.keypoint_posemb_linear(kp2) * valid
            feats = F.grid_sample(emb, (kp2 * 2)[:, :, None], mode="bilinear",
                                  padding_mode="zeros", align_corners=False)
            feats = feats.squeeze(3).transpose(1, 2) * valid
            tokens = tokens.clone()
            tokens[:, k2:k2 + NUM_KEYPOINTS] += self.keypoint_feat_linear(feats)
            kp3 = out["keypoints_3d"]
            kp3 = kp3 - (kp3[:, [PELVIS[0]]] + kp3[:, [PELVIS[1]]]) / 2
            aug[:, k3:k3 + NUM_KEYPOINTS] = self.keypoint3d_posemb_linear(kp3)
        return out

    def _output(self, token, init_pose, init_cam, crop):
        out = self.head_pose(token, init_pose)
        cam = self.head_camera(token, init_cam)
        t, uv, depth = self._project(out["keypoints_3d"], cam, crop)
        out.update(cam=cam, cam_t=t, keypoints_2d=uv, depth=depth, focal=crop.focal,
                   keypoints_2d_crop=self._to_crop(uv, crop))
        return out


def load(checkpoint: Path, mhr_dir: Path, device="cuda", backbone_dtype=torch.bfloat16):
    """Charge SAM 3D Body (checkpoint officiel .ckpt ou state_dict) et le rig MHR."""
    mhr = MHR(mhr_dir)
    with torch.device("meta"):
        model = SAM3DBody(mhr)
    sd = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    sd = sd.get("state_dict", sd)
    periods = sd["backbone.encoder.rope_embed.periods"].float()
    keep = {k for k in model.state_dict()}
    sd = {k: v for k, v in SAM3DBody.convert_state_dict(sd).items() if k in keep}
    sd["backbone.embeddings.mask_token"] = torch.zeros(1, 1, 1280)  # inutilisé
    missing = keep - set(sd)
    if missing:
        raise RuntimeError(f"SAM 3D Body : poids manquants ({sorted(missing)[:5]}…)")
    sd = {k: (v if not v.is_floating_point() else
              v.to(backbone_dtype) if k.startswith("backbone.") else v.float())
          for k, v in sd.items()}
    model.load_state_dict(sd, assign=True)
    # Fréquences de l'encodage de position rotatif : celles du checkpoint.
    model.backbone.rotary_emb.inv_freq = 1.0 / periods
    model.head_pose.mhr = [mhr.to(device)]
    return model.to(device).eval()

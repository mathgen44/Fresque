"""Lecture des fichiers GGUF (llama.cpp) pour les encodeurs de texte.

Seuls l'en-tête et les tenseurs sont lus, sans dépendance : le format est documenté
dans ggml (docs/gguf.md). Les poids quantifiés (Q4_0, Q8_0, Q4_K, Q6_K…) sont
décompressés en BF16 au chargement, puis Fresque les quantifie à nouveau selon le GPU,
comme pour les autres formats. Les noms de llama.cpp (`blk.0.attn_q.weight`) sont
traduits en noms Hugging Face (`model.layers.0.self_attn.q_proj.weight`).
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np

MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32

# Types des valeurs de métadonnées : (format struct, taille).
_SCALARS = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
            5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8),
            12: ("<d", 8)}
_STRING, _ARRAY = 8, 9

# Types ggml des tenseurs : nom, éléments par bloc, octets par bloc.
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 30: ("BF16", 1, 2),
    2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
}
SUPPORTED = {"F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q4_K", "Q5_K",
             "Q6_K"}

# Noms llama.cpp → Hugging Face (Qwen3 et partie texte de Qwen3-VL).
_GLOBAL = {"token_embd": "model.embed_tokens", "output_norm": "model.norm",
           "output": "lm_head"}
_LAYER = {"attn_norm": "input_layernorm", "attn_q": "self_attn.q_proj",
          "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
          "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm",
          "attn_k_norm": "self_attn.k_norm", "ffn_norm": "post_attention_layernorm",
          "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
_BLOCK = re.compile(r"^blk\.(\d+)\.([a-z_]+)\.(weight|bias)$")

# Architectures (`general.architecture`) dont la partie texte vient de Qwen3-VL.
VISION_ARCHS = ("qwen3vl", "qwen3vlmoe")


def hf_name(name: str) -> str:
    """Nom Hugging Face d'un tenseur GGUF ; inconnu : préfixé par `gguf.`."""
    if m := _BLOCK.match(name):
        layer, part, kind = m.groups()
        if part in _LAYER:
            return f"model.layers.{layer}.{_LAYER[part]}.{kind}"
    stem, _, kind = name.rpartition(".")
    if stem in _GLOBAL:
        return f"{_GLOBAL[stem]}.{kind}"
    return f"gguf.{name}"


class _Reader:
    def __init__(self, f):
        self.f = f

    def unpack(self, fmt: str, size: int):
        return struct.unpack(fmt, self.f.read(size))[0]

    def string(self) -> str:
        return self.f.read(self.unpack("<Q", 8)).decode("utf-8", errors="replace")

    def value(self, kind: int, keep: bool = True):
        if kind in _SCALARS:
            return self.unpack(*_SCALARS[kind])
        if kind == _STRING:
            return self.string()
        if kind == _ARRAY:
            item, count = self.unpack("<I", 4), self.unpack("<Q", 8)
            if item in _SCALARS:  # tableau de nombres : lu d'un bloc
                size = _SCALARS[item][1] * count
                data = self.f.read(size)
                return list(struct.unpack(f"<{count}{_SCALARS[item][0][1]}", data)) if keep \
                    and count <= 4096 else None
            for _ in range(count):  # chaînes (vocabulaire) : sautées
                if item == _STRING:
                    self.f.seek(self.unpack("<Q", 8), 1)
                else:
                    self.value(item, keep=False)
            return None
        raise ValueError(f"type de métadonnée GGUF inconnu : {kind}")


_CACHE: dict[tuple, tuple[dict, dict]] = {}


def read(path: Path) -> tuple[dict, dict]:
    """(métadonnées, tenseurs) d'un GGUF. Tenseur : nom GGUF → {type, shape (ordre
    PyTorch), offset (absolu), nbytes}. Les tableaux de chaînes ne sont pas gardés."""
    path = Path(path)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key in _CACHE:
        return _CACHE[key]
    with open(path, "rb") as f:
        if f.read(4) != MAGIC:
            raise ValueError("ce n'est pas un fichier GGUF")
        r = _Reader(f)
        version = r.unpack("<I", 4)
        if version < 2:
            raise ValueError(f"GGUF version {version} non prise en charge")
        n_tensors, n_kv = r.unpack("<Q", 8), r.unpack("<Q", 8)
        meta = {}
        for _ in range(n_kv):
            name = r.string()
            meta[name] = r.value(r.unpack("<I", 4))
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            dims = [r.unpack("<Q", 8) for _ in range(r.unpack("<I", 4))]
            infos.append((name, dims, r.unpack("<I", 4), r.unpack("<Q", 8)))
        align = int(meta.get("general.alignment") or DEFAULT_ALIGNMENT)
        start = -(-f.tell() // align) * align
    tensors = {}
    for name, dims, kind, offset in infos:
        tname, block, size = TYPES.get(kind, (f"type {kind}", 1, 0))
        numel = int(np.prod(dims)) if dims else 1
        tensors[name] = {"type": tname, "shape": list(reversed(dims)),
                         "offset": start + offset, "nbytes": numel // block * size}
    _CACHE[key] = (meta, tensors)
    return meta, tensors


def string_arrays(path: Path, keys: tuple[str, ...]) -> dict[str, list]:
    """Tableaux de métadonnées que `read` ne garde pas (vocabulaire, fusions BPE, types
    des jetons) : clé → liste. Relit l'en-tête jusqu'à la dernière clé demandée."""
    wanted, out = set(keys), {}
    with open(path, "rb") as f:
        if f.read(4) != MAGIC:
            raise ValueError("ce n'est pas un fichier GGUF")
        r = _Reader(f)
        r.unpack("<I", 4)
        r.unpack("<Q", 8)
        n_kv = r.unpack("<Q", 8)
        for _ in range(n_kv):
            if wanted <= out.keys():
                break
            name, kind = r.string(), r.unpack("<I", 4)
            if name not in wanted or kind != _ARRAY:
                r.value(kind, keep=False)
                continue
            item, count = r.unpack("<I", 4), r.unpack("<Q", 8)
            if item == _STRING:
                out[name] = [r.string() for _ in range(count)]
            elif item in _SCALARS:
                fmt, size = _SCALARS[item]
                out[name] = list(struct.unpack(f"<{count}{fmt[1]}", f.read(size * count)))
            else:
                raise ValueError(f"tableau GGUF {name} : type {item} non pris en charge")
    return out


def tensor_values(path: Path, names=None):
    """Tenseurs GGUF en float32 (numpy), sous leurs noms llama.cpp, un à la fois : itère
    sur (nom, tableau) ; `names` limite la lecture."""
    _, tensors = read(path)
    data = np.memmap(path, dtype=np.uint8, mode="r")
    try:
        for name, info in tensors.items():
            if names is not None and name not in names:
                continue
            numel = int(np.prod(info["shape"])) if info["shape"] else 1
            raw = np.asarray(data[info["offset"]:info["offset"] + info["nbytes"]])
            yield name, dequantize(raw, info["type"], numel).reshape(info["shape"])
    finally:
        del data


def header(path: Path) -> dict:
    """En-tête à la façon de safetensors (noms Hugging Face, `dtype`, `shape`), pour la
    détection du catalogue. Le type GGUF est noté `GGUF_<type>`."""
    _, tensors = read(path)
    return {hf_name(n): {"dtype": f"GGUF_{t['type']}", "shape": t["shape"]}
            for n, t in tensors.items()}


def architecture(path: Path) -> str:
    return str(read(path)[0].get("general.architecture", ""))


def unsupported(path: Path) -> list[str]:
    """Types de tenseurs que Fresque ne sait pas décompresser (ex. Q3_K, IQ4_XS)."""
    return sorted({t["type"] for t in read(path)[1].values() if t["type"] not in SUPPORTED})


# --- Décompression (formules de ggml-quants.c) --------------------------------------------


def _f16(raw: np.ndarray) -> np.ndarray:
    return raw.copy().view(np.float16).astype(np.float32)


def _scale_min_k4(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Échelles et minimums 6 bits des blocs K (8 par super-bloc), `scales` : (n, 12)."""
    s = scales.astype(np.uint8)
    sc = np.empty((len(s), 8), np.uint8)
    mn = np.empty((len(s), 8), np.uint8)
    sc[:, :4] = s[:, :4] & 63
    mn[:, :4] = s[:, 4:8] & 63
    sc[:, 4:] = (s[:, 8:12] & 0xF) | ((s[:, :4] >> 6) << 4)
    mn[:, 4:] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)


def _nibbles(qs: np.ndarray) -> np.ndarray:
    """(n, k) octets → (n, 2k) : les k poids faibles puis les k poids forts."""
    return np.concatenate([qs & 0xF, qs >> 4], axis=1)


def dequantize(raw: np.ndarray, kind: str, numel: int) -> np.ndarray:
    """Octets bruts d'un tenseur → valeurs float32 (vecteur de `numel` éléments)."""
    if kind == "F32":
        return raw.view(np.float32).copy()
    if kind == "F16":
        return raw.view(np.float16).astype(np.float32)
    if kind == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    _, block, size = next(v for v in TYPES.values() if v[0] == kind)
    b = raw.reshape(-1, size)
    if kind == "Q8_0":
        y = _f16(b[:, :2]) * b[:, 2:].view(np.int8).astype(np.float32)
    elif kind in ("Q4_0", "Q4_1"):
        head = 2 if kind == "Q4_0" else 4
        q = _nibbles(b[:, head:]).astype(np.float32)
        y = _f16(b[:, :2]) * (q - 8 if kind == "Q4_0" else q)
        if kind == "Q4_1":
            y += _f16(b[:, 2:4])
    elif kind in ("Q5_0", "Q5_1"):
        head = 2 if kind == "Q5_0" else 4
        qh = b[:, head:head + 4].copy().view(np.uint32)  # (n, 1)
        bits = ((qh >> np.arange(32, dtype=np.uint32)) & 1).astype(np.uint8) << 4
        q = (_nibbles(b[:, head + 4:]) | bits).astype(np.float32)
        y = _f16(b[:, :2]) * (q - 16 if kind == "Q5_0" else q)
        if kind == "Q5_1":
            y += _f16(b[:, 2:4])
    elif kind in ("Q4_K", "Q5_K"):
        d, dmin = _f16(b[:, :2]), _f16(b[:, 2:4])
        sc, mn = _scale_min_k4(b[:, 4:16])
        if kind == "Q4_K":
            qs, qh = b[:, 16:144], None
        else:
            qh, qs = b[:, 16:48], b[:, 48:176]
        parts = []
        for j in range(4):  # 4 × 64 poids : 32 avec les bits faibles, 32 avec les forts
            ql = qs[:, 32 * j:32 * j + 32]
            lo, hi = (ql & 0xF).astype(np.float32), (ql >> 4).astype(np.float32)
            if qh is not None:
                lo += ((qh >> (2 * j)) & 1) * 16
                hi += ((qh >> (2 * j + 1)) & 1) * 16
            parts.append(d * sc[:, 2 * j:2 * j + 1] * lo - dmin * mn[:, 2 * j:2 * j + 1])
            parts.append(d * sc[:, 2 * j + 1:2 * j + 2] * hi
                         - dmin * mn[:, 2 * j + 1:2 * j + 2])
        y = np.concatenate(parts, axis=1)
    elif kind == "Q6_K":
        ql, qh = b[:, :128], b[:, 128:192]
        sc = b[:, 192:208].view(np.int8).astype(np.float32)
        d = _f16(b[:, 208:210])
        parts = []
        for half in range(2):  # 2 × 128 poids
            lo, hi, s = ql[:, 64 * half:64 * half + 64], qh[:, 32 * half:32 * half + 32], \
                sc[:, 8 * half:8 * half + 8]
            quads = [(lo[:, :32] & 0xF) | ((hi & 3) << 4),
                     (lo[:, 32:] & 0xF) | (((hi >> 2) & 3) << 4),
                     (lo[:, :32] >> 4) | (((hi >> 4) & 3) << 4),
                     (lo[:, 32:] >> 4) | (((hi >> 6) & 3) << 4)]
            for k, q in enumerate(quads):  # 16 poids par échelle
                q = q.astype(np.float32) - 32
                scale = np.repeat(s[:, 2 * k:2 * k + 2], 16, axis=1)
                parts.append(d * scale * q)
        y = np.concatenate(parts, axis=1)
    else:
        raise ValueError(f"poids GGUF de type {kind} non pris en charge")
    out = y.reshape(-1)
    if out.size != numel:
        raise ValueError(f"taille GGUF incohérente ({out.size} au lieu de {numel})")
    return out


def read_state_dict(path: Path, keep=lambda k: True, rename=lambda k: k) -> dict:
    """Tenseurs du GGUF en BF16, sous leurs noms Hugging Face (passés à `keep` et
    `rename`, comme pour `sources.read_state_dict`)."""
    import torch

    _, tensors = read(path)
    data = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for name, info in tensors.items():
        key = hf_name(name)
        if not keep(key):
            continue
        numel = int(np.prod(info["shape"])) if info["shape"] else 1
        raw = np.asarray(data[info["offset"]:info["offset"] + info["nbytes"]])
        values = dequantize(raw, info["type"], numel).reshape(info["shape"])
        out[rename(key)] = torch.from_numpy(values).to(torch.bfloat16)
    del data
    return out

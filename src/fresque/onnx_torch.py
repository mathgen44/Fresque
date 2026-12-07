"""Petit interpréteur PyTorch pour un réseau ONNX simple (SFace), sans dépendance.

OpenCV exécute SFace mais ne fournit pas de gradient. Ici, le fichier ONNX est lu par
un décodeur protobuf minimal, et ses opérations (convolutions, normalisation, PReLU,
couche dense) rejouées en PyTorch : le descripteur du visage devient dérivable, ce que
demande le guidage d'identité pendant le débruitage.
"""

from __future__ import annotations

import struct


def _varint(b: bytes, i: int) -> tuple[int, int]:
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def _fields(b: bytes) -> list[tuple[int, int, object]]:
    """Champs d'un message protobuf : (numéro, type, valeur)."""
    i, out = 0, []
    while i < len(b):
        key, i = _varint(b, i)
        f, t = key >> 3, key & 7
        if t == 0:
            v, i = _varint(b, i)
        elif t == 1:
            v, i = b[i:i + 8], i + 8
        elif t == 2:
            n, i = _varint(b, i)
            v, i = b[i:i + n], i + n
        elif t == 5:
            v, i = b[i:i + 4], i + 4
        else:
            raise ValueError(f"type protobuf {t} non géré")
        out.append((f, t, v))
    return out


def _ints(entries) -> list[int]:
    """Entiers répétés, empaquetés (type 2) ou non."""
    out = []
    for t, v in entries:
        if t == 2:
            i = 0
            while i < len(v):
                x, i = _varint(v, i)
                out.append(x - (1 << 64) if x >= 1 << 63 else x)
        else:
            out.append(v - (1 << 64) if v >= 1 << 63 else v)
    return out


def _tensor(b: bytes):
    import numpy as np

    fs = _fields(b)
    dims = _ints([(t, v) for f, t, v in fs if f == 1])
    dtype = next((v for f, _, v in fs if f == 2), 1)
    name = next((bytes(v).decode() for f, _, v in fs if f == 8), "")
    raw = next((v for f, _, v in fs if f == 9), None)
    if dtype == 1:  # float32
        if raw is not None:
            arr = np.frombuffer(raw, "<f4")
        else:
            arr = np.concatenate([
                np.frombuffer(v, "<f4") if t == 2 else np.array(struct.unpack("<f", v))
                for f, t, v in fs if f == 4] or [np.zeros(0, np.float32)])
    elif dtype == 7:  # int64
        arr = np.frombuffer(raw, "<i8") if raw is not None else np.array(
            _ints([(t, v) for f, t, v in fs if f == 7]), np.int64)
    else:
        raise ValueError(f"type de tenseur {dtype} non géré ({name})")
    return name, arr.reshape(dims).copy()


def _attribute(b: bytes):
    fs = _fields(b)
    name = next(bytes(v).decode() for f, _, v in fs if f == 1)
    for f, _t, v in fs:
        if f == 2:
            return name, struct.unpack("<f", v)[0]
        if f == 3:
            return name, v - (1 << 64) if v >= 1 << 63 else v
    ints = _ints([(t, v) for f, t, v in fs if f == 8])
    return name, ints


def load(path):
    """Module PyTorch équivalent au réseau ONNX `path`."""
    import torch
    import torch.nn.functional as F  # noqa: N812

    model = _fields(open(path, "rb").read())
    graph = _fields(next(v for f, _, v in model if f == 7))
    weights = dict(_tensor(v) for f, _, v in graph if f == 5)
    nodes = []
    for f, _, v in graph:
        if f != 1:
            continue
        fs = _fields(v)
        nodes.append((
            next(bytes(x).decode() for k, _, x in fs if k == 4),
            [bytes(x).decode() for k, _, x in fs if k == 1],
            [bytes(x).decode() for k, _, x in fs if k == 2],
            dict(_attribute(x) for k, _, x in fs if k == 5),
        ))
    inputs = [bytes(_fields(v)[0][2]).decode() for f, _, v in graph if f == 11]
    outputs = [bytes(_fields(v)[0][2]).decode() for f, _, v in graph if f == 12]
    entry = next(n for n in inputs if n not in weights)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.names = {}
            for i, (name, arr) in enumerate(weights.items()):
                self.register_buffer(f"w{i}", torch.from_numpy(arr))
                self.names[name] = f"w{i}"

        def forward(self, x):
            env = {entry: x}

            def get(name):
                return env[name] if name in env else getattr(self, self.names[name])

            for op, ins, outs, at in nodes:
                a = [get(n) for n in ins if n]
                if op == "Conv":
                    pads = at.get("pads", [0, 0, 0, 0])
                    h = a[0]
                    if pads[0] != pads[2] or pads[1] != pads[3]:
                        h = F.pad(h, (pads[1], pads[3], pads[0], pads[2]))
                        pads = [0, 0, 0, 0]
                    y = F.conv2d(h, a[1], a[2] if len(a) > 2 else None,
                                 stride=at.get("strides", 1), padding=(pads[0], pads[1]),
                                 dilation=at.get("dilations", 1), groups=at.get("group", 1))
                elif op == "BatchNormalization":
                    y = F.batch_norm(a[0], a[3], a[4], a[1], a[2], False, 0.0,
                                     at.get("epsilon", 1e-5))
                elif op == "PRelu":
                    slope = a[1]
                    if slope.dim() == 1:
                        slope = slope.view(1, -1, 1, 1) if a[0].dim() == 4 else slope
                    y = torch.clamp(a[0], min=0) + slope * torch.clamp(a[0], max=0)
                elif op == "Sub":
                    y = a[0] - a[1]
                elif op == "Mul":
                    y = a[0] * a[1]
                elif op == "Add":
                    y = a[0] + a[1]
                elif op == "Dropout":
                    y = a[0]
                elif op == "Flatten":
                    y = torch.flatten(a[0], at.get("axis", 1))
                elif op == "Gemm":
                    b = a[1].t() if at.get("transB", 0) else a[1]
                    y = at.get("alpha", 1.0) * (a[0] @ b)
                    if len(a) > 2:
                        y = y + at.get("beta", 1.0) * a[2]
                else:
                    raise ValueError(f"opération ONNX non gérée : {op}")
                env[outs[0]] = y
            return env[outputs[0]]

    return Net().eval()

"""Encodeurs de texte GGUF : lecture, décompression, détection par le catalogue."""

import struct

import numpy as np
import pytest

from fresque import catalog as cat
from fresque import gguf
from fresque.pipelines import sources

TYPE_ID = {v[0]: k for k, v in gguf.TYPES.items()}


def _string(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tensors: dict, arch="qwen3", extra_meta=()):
    """GGUF minimal : `tensors` nom → (type, forme PyTorch, octets bruts)."""
    kv = [("general.architecture", 8, _string(arch)),
          ("general.alignment", 4, struct.pack("<I", 32)),
          # Vocabulaire : tableau de chaînes, sauté à la lecture.
          ("tokenizer.ggml.tokens", 9,
           struct.pack("<IQ", 8, 3) + b"".join(_string(t) for t in ("a", "bb", "ccc")))]
    kv += list(extra_meta)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, kind, value in kv:
        head += _string(key) + struct.pack("<I", kind) + value
    data, infos = b"", b""
    for name, (kind, shape, raw) in tensors.items():
        data += b"\0" * (-len(data) % 32)
        infos += _string(name) + struct.pack("<I", len(shape))
        infos += b"".join(struct.pack("<Q", d) for d in reversed(shape))
        infos += struct.pack("<IQ", TYPE_ID[kind], len(data))
        data += raw
    head += infos
    head += b"\0" * (-len(head) % 32)
    path.write_bytes(head + data)


# --- Références scalaires, transcrites de ggml-quants.c --------------------------------


def _h(b, i):
    return float(np.frombuffer(bytes(b[i:i + 2]), np.float16)[0])


def ref_block(kind, b):
    b = bytes(b)
    y = []
    if kind == "Q8_0":
        d = _h(b, 0)
        return [d * v for v in np.frombuffer(b[2:], np.int8)]
    if kind in ("Q4_0", "Q4_1"):
        d = _h(b, 0)
        m = _h(b, 2) if kind == "Q4_1" else 0.0
        qs = b[4:] if kind == "Q4_1" else b[2:]
        off = 0 if kind == "Q4_1" else 8
        lo = [((q & 0xF) - off) * d + m for q in qs]
        hi = [((q >> 4) - off) * d + m for q in qs]
        return lo + hi
    if kind in ("Q5_0", "Q5_1"):
        d = _h(b, 0)
        m = _h(b, 2) if kind == "Q5_1" else 0.0
        h0 = 4 if kind == "Q5_1" else 2
        (qh,) = struct.unpack("<I", b[h0:h0 + 4])
        qs = b[h0 + 4:]
        off = 0 if kind == "Q5_1" else 16
        lo, hi = [], []
        for j in range(16):
            xh0 = ((qh >> j) << 4) & 0x10
            xh1 = (qh >> (j + 12)) & 0x10
            lo.append(((qs[j] & 0xF) | xh0) - off)
            hi.append(((qs[j] >> 4) | xh1) - off)
        return [v * d + m for v in lo + hi]

    def scale_min(j, q):
        if j < 4:
            return q[j] & 63, q[j + 4] & 63
        return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)

    if kind in ("Q4_K", "Q5_K"):
        d, dmin, scales = _h(b, 0), _h(b, 2), b[4:16]
        qh, qs = (None, b[16:144]) if kind == "Q4_K" else (b[16:48], b[48:176])
        u1, u2 = 1, 2
        for j in range(4):
            ql = qs[32 * j:32 * j + 32]
            sc, mn = scale_min(2 * j, scales)
            d1, m1 = d * sc, dmin * mn
            sc, mn = scale_min(2 * j + 1, scales)
            d2, m2 = d * sc, dmin * mn
            for q, h in zip(ql, qh or [0] * 32, strict=True):
                y.append(d1 * ((q & 0xF) + (16 if h & u1 else 0)) - m1)
            for q, h in zip(ql, qh or [0] * 32, strict=True):
                y.append(d2 * ((q >> 4) + (16 if h & u2 else 0)) - m2)
            u1, u2 = u1 << 2, u2 << 2
        return y
    if kind == "Q6_K":
        ql, qh = b[:128], b[128:192]
        sc = np.frombuffer(b[192:208], np.int8)
        d = _h(b, 208)
        out = [0.0] * 256
        for n in range(2):
            o, lo, hi, s = 128 * n, ql[64 * n:], qh[32 * n:], sc[8 * n:]
            for k in range(32):
                i = k // 16
                q1 = ((lo[k] & 0xF) | (((hi[k] >> 0) & 3) << 4)) - 32
                q2 = ((lo[k + 32] & 0xF) | (((hi[k] >> 2) & 3) << 4)) - 32
                q3 = ((lo[k] >> 4) | (((hi[k] >> 4) & 3) << 4)) - 32
                q4 = ((lo[k + 32] >> 4) | (((hi[k] >> 6) & 3) << 4)) - 32
                out[o + k] = d * s[i] * q1
                out[o + k + 32] = d * s[i + 2] * q2
                out[o + k + 64] = d * s[i + 4] * q3
                out[o + k + 96] = d * s[i + 6] * q4
        return out
    raise AssertionError(kind)


def random_blocks(kind, n, rng):
    """Blocs aléatoires valides : échelles fp16 raisonnables, reste aléatoire."""
    _, _, size = next(v for v in gguf.TYPES.values() if v[0] == kind)
    raw = rng.integers(0, 256, (n, size), dtype=np.uint8)
    scale = lambda: rng.uniform(0.001, 0.05, (n, 1)).astype(np.float16).view(np.uint8)  # noqa: E731
    if kind == "Q6_K":
        raw[:, 208:210] = scale()
    else:
        raw[:, 0:2] = scale()
        if kind in ("Q4_1", "Q5_1", "Q4_K", "Q5_K"):
            raw[:, 2:4] = scale()
    return raw


@pytest.mark.parametrize("kind", ["Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q4_K", "Q5_K",
                                  "Q6_K"])
def test_decompression_identique_a_ggml(kind):
    rng = np.random.default_rng(0)
    blocks = random_blocks(kind, 3, rng)
    _, per, _ = next(v for v in gguf.TYPES.values() if v[0] == kind)
    got = gguf.dequantize(blocks.reshape(-1), kind, 3 * per)
    want = np.concatenate([ref_block(kind, blk) for blk in blocks]).astype(np.float32)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


def test_formats_simples():
    v = np.array([1.5, -2.25, 3.0], np.float32)
    assert np.array_equal(gguf.dequantize(v.view(np.uint8), "F32", 3), v)
    assert np.array_equal(gguf.dequantize(v.astype(np.float16).view(np.uint8), "F16", 3), v)
    bf16 = (v.view(np.uint32) >> 16).astype(np.uint16)
    assert np.array_equal(gguf.dequantize(bf16.view(np.uint8), "BF16", 3), v)


def test_noms_llama_cpp_vers_hugging_face():
    assert gguf.hf_name("token_embd.weight") == "model.embed_tokens.weight"
    assert gguf.hf_name("blk.12.attn_q.weight") == "model.layers.12.self_attn.q_proj.weight"
    assert gguf.hf_name("blk.0.attn_k_norm.weight") == "model.layers.0.self_attn.k_norm.weight"
    assert gguf.hf_name("blk.3.ffn_down.weight") == "model.layers.3.mlp.down_proj.weight"
    assert gguf.hf_name("blk.3.ffn_norm.weight") == \
        "model.layers.3.post_attention_layernorm.weight"
    assert gguf.hf_name("output_norm.weight") == "model.norm.weight"
    assert gguf.hf_name("rope_freqs.weight") == "gguf.rope_freqs.weight"


def tiny_qwen3(path, arch="qwen3", kind="Q8_0", hidden=64, layers=2, rng=None):
    """Petit « Qwen3 » : dimensions multiples de 256 là où les blocs K l'exigent."""
    rng = rng or np.random.default_rng(1)
    per = next(v for v in gguf.TYPES.values() if v[0] == kind)[1]

    def quant(shape):
        n = int(np.prod(shape)) // per
        return (kind, shape, random_blocks(kind, n, rng).tobytes())

    def f32(shape):
        return ("F32", shape, rng.standard_normal(shape).astype(np.float32).tobytes())

    head, heads, kv = 32, hidden // 32 * 2, hidden // 32
    t = {"token_embd.weight": quant([16, hidden]), "output_norm.weight": f32([hidden])}
    for i in range(layers):
        t |= {f"blk.{i}.attn_norm.weight": f32([hidden]),
              f"blk.{i}.attn_q.weight": quant([heads * head, hidden]),
              f"blk.{i}.attn_k.weight": quant([kv * head, hidden]),
              f"blk.{i}.attn_v.weight": quant([kv * head, hidden]),
              f"blk.{i}.attn_output.weight": quant([hidden, heads * head]),
              f"blk.{i}.attn_q_norm.weight": f32([head]),
              f"blk.{i}.attn_k_norm.weight": f32([head]),
              f"blk.{i}.ffn_norm.weight": f32([hidden]),
              f"blk.{i}.ffn_gate.weight": quant([4 * hidden, hidden]),
              f"blk.{i}.ffn_up.weight": quant([4 * hidden, hidden]),
              f"blk.{i}.ffn_down.weight": quant([hidden, 4 * hidden])}
    write_gguf(path, t, arch=arch)
    return t


def test_catalogue_reconnait_un_qwen3_gguf(tmp_path):
    path = tmp_path / "qwen3-mini-q8_0.gguf"
    tiny_qwen3(path)
    f = cat.inspect_file(path, "text_encoder")
    assert isinstance(f, cat.ModelFile), f
    assert f.config["hidden_size"] == 64 and f.config["num_hidden_layers"] == 2
    assert f.config["num_attention_heads"] == 4 and f.config["num_key_value_heads"] == 2
    assert f.config["head_dim"] == 32 and f.config["intermediate_size"] == 256
    assert f.config["prefix"] == "model." and f.config["vision"] is False
    assert f.fp8  # quantifié : décompressé au chargement


def test_qwen3_vl_gguf_compte_comme_vision(tmp_path):
    path = tmp_path / "qwen3vl-mini.gguf"
    tiny_qwen3(path, arch="qwen3vl")
    assert cat.inspect_file(path, "text_encoder").config["vision"] is True


def test_types_non_pris_en_charge_et_modeles_gguf_refuses(tmp_path):
    path = tmp_path / "q3.gguf"
    t = tiny_qwen3(path, kind="Q8_0")
    _, shape, _ = t["blk.0.ffn_up.weight"]
    t["blk.0.ffn_up.weight"] = ("Q3_K", [256, 256], b"\0" * 110 * 256)
    write_gguf(path, t)
    reason = cat.inspect_file(path, "text_encoder")
    assert isinstance(reason, str) and "Q3_K" in reason
    assert "encodeurs de texte seulement" in cat.inspect_file(path, "transformer")


def test_lecture_des_poids_en_bf16(tmp_path):
    import torch

    path = tmp_path / "qwen3-mini.gguf"
    t = tiny_qwen3(path, kind="Q4_K", hidden=256, layers=1)
    state = sources.read_state_dict(path, keep=lambda k: "mlp" not in k)
    assert "model.layers.0.mlp.up_proj.weight" not in state
    w = state["model.layers.0.self_attn.q_proj.weight"]
    assert w.dtype == torch.bfloat16 and tuple(w.shape) == (512, 256)
    kind, shape, raw = t["blk.0.attn_q.weight"]
    blocks = np.frombuffer(raw, np.uint8).reshape(-1, 144)
    want = np.concatenate([ref_block("Q4_K", b) for b in blocks]).reshape(shape)
    torch.testing.assert_close(w.float(), torch.from_numpy(want).bfloat16().float())
    norm = state["model.layers.0.self_attn.q_norm.weight"]
    _, _, raw = t["blk.0.attn_q_norm.weight"]
    assert torch.equal(norm, torch.from_numpy(np.frombuffer(raw, np.float32).copy()).bfloat16())


def test_scan_associe_un_encodeur_gguf(tmp_path, monkeypatch):
    enc = tmp_path / "text_encoders"
    enc.mkdir()
    tiny_qwen3(enc / "qwen3-mini.gguf")
    (tmp_path / "diffusion_models").mkdir()
    (tmp_path / "diffusion_models" / "modele.gguf").write_bytes(b"GGUF")
    c = cat.scan([tmp_path])
    assert [f.name for f in c.files] == ["qwen3-mini"]
    assert any(p.name == "modele.gguf" and "encodeurs de texte" in why
               for p, why in c.ignored)


def test_gguf_jamais_choisi_automatiquement_devant_un_safetensors(tmp_path):
    gg = cat.ModelFile(tmp_path / "A-q8.gguf", "text_encoder", "qwen3", "hf",
                       {"hidden_size": 64, "vision": True}, 1, True)
    st = cat.ModelFile(tmp_path / "z-int8.safetensors", "text_encoder", "qwen3", "hf",
                       {"hidden_size": 64, "vision": True}, 1, True)
    tr = cat.ModelFile(tmp_path / "f3.safetensors", "transformer", "flux3", "bfl",
                       {"joint_attention_dim": 8 * 64}, 1, False)
    assert [f.name for f in cat.compatible_text_encoders(tr, [gg, st])] == ["z-int8", "A-q8"]

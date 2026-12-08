"""Catalogue des modèles (dossiers façon ComfyUI) et décompression des formats ComfyUI."""

import importlib.util

import pytest
import torch
from safetensors.torch import save_file

from fresque import catalog


def _flux2_bfl(path, hidden=64, txt=96, double=2, single=3, fp8=False):
    """Mini modèle FLUX.2 au format d'origine (BFL), éventuellement en FP8 ComfyUI."""
    t = {
        "img_in.weight": torch.zeros(hidden, 128, dtype=torch.bfloat16),
        "txt_in.weight": torch.zeros(hidden, txt, dtype=torch.bfloat16),
        "final_layer.linear.weight": torch.zeros(128, hidden, dtype=torch.bfloat16),
    }
    for i in range(double):
        w = torch.zeros(6 * hidden, hidden)
        if fp8:
            t[f"double_blocks.{i}.img_mlp.0.weight"] = w.to(torch.float8_e4m3fn)
            t[f"double_blocks.{i}.img_mlp.0.weight_scale"] = torch.tensor(0.5)
        else:
            t[f"double_blocks.{i}.img_mlp.0.weight"] = w.to(torch.bfloat16)
    for i in range(single):
        t[f"single_blocks.{i}.linear1.weight"] = torch.zeros(8, hidden, dtype=torch.bfloat16)
    save_file(t, path)


def _qwen3(path, hidden=32, layers=30, prefix="model."):
    t = {f"{prefix}embed_tokens.weight": torch.zeros(100, hidden, dtype=torch.bfloat16)}
    for i in range(layers):
        p = f"{prefix}layers.{i}"
        t[f"{p}.self_attn.q_proj.weight"] = torch.zeros(hidden, hidden, dtype=torch.bfloat16)
        t[f"{p}.self_attn.k_proj.weight"] = torch.zeros(hidden // 2, hidden, dtype=torch.bfloat16)
        t[f"{p}.self_attn.q_norm.weight"] = torch.zeros(8, dtype=torch.bfloat16)
        t[f"{p}.mlp.gate_proj.weight"] = torch.zeros(3 * hidden, hidden, dtype=torch.bfloat16)
    save_file(t, path)


@pytest.fixture
def models(tmp_path):
    for sub in ("diffusion_models", "text_encoders", "vae"):
        (tmp_path / sub).mkdir()
    return tmp_path


def test_modele_reconnu_et_associe_a_son_encodeur(models):
    _flux2_bfl(models / "diffusion_models" / "klein-mini.safetensors", txt=96, fp8=True)
    _qwen3(models / "text_encoders" / "qwen-mini.safetensors", hidden=32)  # 3 × 32 = 96
    _qwen3(models / "text_encoders" / "qwen-autre.safetensors", hidden=48)  # incompatible
    c = catalog.scan([models])
    entry = c.find("klein-mini")
    assert entry is not None and entry.source == "files"
    assert entry.text_encoder.name == "qwen-mini"
    assert entry.vae is None  # VAE FLUX.2 par défaut
    cfg = entry.transformer.config
    assert (cfg["num_layers"], cfg["num_single_layers"], cfg["hidden"]) == (2, 3, 64)
    assert cfg["mlp_ratio"] == 3.0 and entry.transformer.fp8
    assert entry.transformer.layout == "bfl"


def test_sans_encodeur_compatible_le_fichier_est_signale(models):
    _flux2_bfl(models / "diffusion_models" / "seul.safetensors", txt=300)
    c = catalog.scan([models])
    assert c.find("seul") is None
    assert any(p.name == "seul.safetensors" and "encodeur" in r for p, r in c.ignored)


def test_fichier_inconnu_ignore_avec_sa_raison(models):
    save_file({"x": torch.zeros(2)}, models / "diffusion_models" / "autre.safetensors")
    c = catalog.scan([models])
    assert c.ignored and "non reconnue" in c.ignored[0][1]


def test_dossiers_supplementaires_et_premier_trouve_prioritaire(tmp_path, models):
    extra = tmp_path / "comfyui"
    for sub in ("unet", "clip"):
        (extra / sub).mkdir(parents=True)
    _flux2_bfl(extra / "unet" / "klein-extra.safetensors", txt=96)
    _qwen3(extra / "clip" / "qwen-extra.safetensors", hidden=32, prefix="")
    c = catalog.scan([models, extra])
    entry = c.find("klein-extra")
    assert entry and entry.text_encoder.config["prefix"] == ""


def test_encodeur_non_quantifie_prefere(models):
    _flux2_bfl(models / "diffusion_models" / "k.safetensors", txt=96)
    _qwen3(models / "text_encoders" / "a-bf16.safetensors", hidden=32)
    q = models / "text_encoders" / "b-fp8.safetensors"
    _qwen3(q, hidden=32)
    from safetensors.torch import load_file
    t = load_file(q)
    t["model.layers.0.mlp.gate_proj.weight"] = t["model.layers.0.mlp.gate_proj.weight"].to(
        torch.float8_e4m3fn)
    save_file(t, q)
    assert catalog.scan([models]).find("k").text_encoder.name == "a-bf16"


def test_decompression_fp8_comfyui(tmp_path):
    from fresque.pipelines.sources import read_state_dict

    w = torch.randn(4, 8)
    save_file({"lin.weight": (w / 2).to(torch.float8_e4m3fn), "lin.weight_scale": torch.tensor(2.0),
               "lin.input_scale": torch.tensor(1.0), "norm.scale": torch.ones(8)},
              tmp_path / "f.safetensors")
    sd = read_state_dict(tmp_path / "f.safetensors")
    assert set(sd) == {"lin.weight", "norm.scale"}  # métadonnées ignorées, norme gardée
    assert sd["lin.weight"].dtype == torch.bfloat16
    assert torch.allclose(sd["lin.weight"].float(), w, rtol=0.1, atol=0.05)


def _int8_convrot(w, group=256):
    """Quantifie comme ComfyUI (`int8_convrot`) : rotation de Hadamard par blocs de
    colonnes (W @ Hᵀ), puis INT8 avec une échelle par ligne."""
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
                      dtype=torch.float32)
    h = h4
    while h.shape[0] < group:
        h = torch.kron(h, h4)
    h = h / group ** 0.5
    rot = (w.reshape(w.shape[0], -1, group) @ h.T).reshape(w.shape)
    scale = rot.abs().amax(dim=1, keepdim=True) / 127
    return torch.round(rot / scale).to(torch.int8), scale


def _comfy_quant(conf: dict):
    import json

    return torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)


def test_decompression_int8_convrot_comfyui(tmp_path):
    from fresque.pipelines.sources import read_state_dict

    torch.manual_seed(0)
    w = torch.randn(8, 512) * 0.02
    q, scale = _int8_convrot(w)
    plain_q, plain_scale = torch.round(w / (w.abs().max() / 127)).to(torch.int8),         w.abs().max() / 127
    save_file({
        "a.weight": q, "a.weight_scale": scale,
        "a.comfy_quant": _comfy_quant({"format": "int8_tensorwise", "convrot": True,
                                       "convrot_groupsize": 256}),
        "b.weight": plain_q, "b.weight_scale": plain_scale.reshape(1),
        "b.comfy_quant": _comfy_quant({"format": "int8_tensorwise"}),
        "norm.weight": torch.ones(8, dtype=torch.bfloat16),
    }, tmp_path / "i8.safetensors")
    sd = read_state_dict(tmp_path / "i8.safetensors")
    assert set(sd) == {"a.weight", "b.weight", "norm.weight"}
    assert sd["a.weight"].dtype == torch.bfloat16 and sd["a.weight"].requires_grad is False
    # Sans la rotation inverse, l'erreur serait de l'ordre des poids eux-mêmes.
    assert (sd["a.weight"].float() - w).abs().max() < 0.002
    assert (sd["b.weight"].float() - w).abs().max() < 0.002


def test_int8_de_format_inconnu_refuse_clairement(tmp_path):
    from fresque.pipelines.sources import read_state_dict

    save_file({"a.weight": torch.zeros(4, 4, dtype=torch.int8),
               "a.weight_scale": torch.ones(4, 1),
               "a.comfy_quant": _comfy_quant({"format": "w4a8_int8"})},
              tmp_path / "x.safetensors")
    with pytest.raises(ValueError, match="non pris en charge"):
        read_state_dict(tmp_path / "x.safetensors")


def test_encodeur_qwen3_vl_en_dernier_recours(models):
    """Cas d'un dossier ComfyUI : `qwen3vl_8b_int8_convrot` (Qwen3-VL, INT8) passait
    avant `qwen_3_8b_fp8mixed` par ordre alphabétique."""
    from safetensors.torch import load_file

    _flux2_bfl(models / "diffusion_models" / "k.safetensors", txt=96)
    vl = models / "text_encoders" / "a-qwen3vl-int8.safetensors"
    _qwen3(vl, hidden=32)
    t = load_file(vl)
    t["model.layers.0.mlp.gate_proj.weight"] = torch.zeros(96, 32, dtype=torch.int8)
    t["model.layers.0.mlp.gate_proj.weight_scale"] = torch.ones(96, 1)
    t["model.visual.blocks.0.attn.qkv.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    save_file(t, vl)
    info = catalog.inspect_file(vl, "text_encoder")
    assert info.config["vision"] and info.fp8  # INT8 : à décompresser
    assert catalog.scan([models]).find("k").text_encoder.name == "a-qwen3vl-int8"  # seul
    fp8 = models / "text_encoders" / "b-qwen3-fp8.safetensors"
    _qwen3(fp8, hidden=32)
    t = load_file(fp8)
    t["model.layers.0.mlp.gate_proj.weight"] = t["model.layers.0.mlp.gate_proj.weight"].to(
        torch.float8_e4m3fn)
    save_file(t, fp8)
    assert catalog.scan([models]).find("k").text_encoder.name == "b-qwen3-fp8"


def test_facteurs_nvfp4_dans_l_ordre_de_cublas():
    """Réarrangement de cuBLAS (tel que ComfyUI l'écrit), puis remise à plat."""
    from fresque.pipelines.sources import _from_blocked

    def to_blocked(m):  # comfy_kitchen.float_utils.to_blocked, sans remplissage
        rows, cols = m.shape
        blocks = m.view(rows // 128, 128, cols // 4, 4).permute(0, 2, 1, 3)
        return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(rows, cols)

    scales = torch.arange(256 * 8, dtype=torch.float32).reshape(256, 8)
    assert torch.equal(_from_blocked(to_blocked(scales), 256, 8), scales)


@pytest.mark.skipif(importlib.util.find_spec("torchao") is None, reason="torchao requis")
def test_decompression_nvfp4_identique_a_torchao():
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

    from fresque.pipelines.sources import dequantize_nvfp4

    torch.manual_seed(0)
    w = torch.randn(32, 64) * 0.02
    t = NVFP4Tensor.to_nvfp4(w.to(torch.bfloat16), per_tensor_scale=w.abs().max() / 2688)
    scale = getattr(t, "scale", None)
    if scale is None:
        scale = t._scale_e4m3
    pts = getattr(t, "per_tensor_scale", None)
    if pts is None:
        pts = t._per_tensor_scale
    ref = t.dequantize(torch.float32)
    ours = dequantize_nvfp4(t.qdata.view(torch.uint8), scale.view(32, -1), pts)
    assert (ours - ref).abs().max() < 1e-6

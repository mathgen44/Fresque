"""FLUX 3 Image Klein : reconnaissance des fichiers, chargement, calendrier, positions,
et refus clairs des fonctions propres à FLUX.2 — sans les vrais poids."""

import pytest
import torch
from safetensors.torch import save_file

from fresque import catalog, nodes
from fresque.pipelines import flux3_klein
from fresque.pipelines.sources import FilesSource, split_fused_qkv


def _flux3(path, hidden=64, txt=8 * 32, double=2, single=3, distilled=False, fused=True):
    """Mini FLUX 3 au format BFL/ComfyUI (QKV fusionnés)."""
    z = lambda *s: torch.zeros(*s, dtype=torch.bfloat16)  # noqa: E731
    t = {
        "emb_in.image.weight": z(hidden, 128), "emb_in.image_cond.weight": z(hidden, 128),
        "txt_in.weight": z(hidden, txt),
        "early_stream_modulations.image.lin.weight": z(6 * hidden, hidden),
        "final_layer.image.linear.weight": z(128, hidden),
    }
    for i in range(double):
        t[f"txt_mode_blocks.{i}.norm.weight"] = z(hidden)
    for i in range(single):
        t[f"single_blocks.{i}.mlp_in.weight"] = z(6 * hidden, hidden)  # 2 × 3 × hidden
        if fused:
            t[f"single_blocks.{i}.attn.qkv.weight"] = z(3 * hidden, hidden)
    if distilled:
        t["ref_time_in.in_layer.weight"] = z(hidden, 256)
    save_file(t, path)


def _qwen(path, hidden=32, layers=34, vision=True):
    prefix = "model.language_model." if vision else "model."
    t = {f"{prefix}embed_tokens.weight": torch.zeros(100, hidden, dtype=torch.bfloat16)}
    for i in range(layers):
        p = f"{prefix}layers.{i}"
        t[f"{p}.self_attn.q_proj.weight"] = torch.zeros(hidden, hidden, dtype=torch.bfloat16)
        t[f"{p}.self_attn.k_proj.weight"] = torch.zeros(hidden // 2, hidden,
                                                        dtype=torch.bfloat16)
        t[f"{p}.self_attn.q_norm.weight"] = torch.zeros(8, dtype=torch.bfloat16)
        t[f"{p}.mlp.gate_proj.weight"] = torch.zeros(3 * hidden, hidden, dtype=torch.bfloat16)
    if vision:
        t["model.visual.patch_embed.proj.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    save_file(t, path)


@pytest.fixture
def models(tmp_path):
    for sub in ("diffusion_models", "text_encoders", "vae"):
        (tmp_path / sub).mkdir()
    return tmp_path


def test_flux3_reconnu_et_associe_a_qwen3_vl(models):
    _flux3(models / "diffusion_models" / "f3-base.safetensors")
    _flux3(models / "diffusion_models" / "f3-dist.safetensors", distilled=True)
    _qwen(models / "text_encoders" / "qwen3vl.safetensors", hidden=32)  # 8 × 32
    _qwen(models / "text_encoders" / "qwen3-texte.safetensors", hidden=32, vision=False)
    c = catalog.scan([models])
    base, dist = c.find("f3-base"), c.find("f3-dist")
    assert base.family == dist.family == "flux3"
    assert base.text_encoder.name == dist.text_encoder.name == "qwen3vl"  # jamais Qwen3
    assert not base.distilled and dist.distilled  # « flow map » lu dans les poids
    cfg = base.transformer.config
    assert (cfg["num_layers"], cfg["num_single_layers"], cfg["hidden"]) == (2, 3, 64)
    assert cfg["mlp_ratio"] == 3.0 and cfg["joint_attention_dim"] == 256


def test_flux3_sans_qwen3_vl_signale(models):
    _flux3(models / "diffusion_models" / "f3.safetensors")
    _qwen(models / "text_encoders" / "qwen3-texte.safetensors", hidden=32, vision=False)
    c = catalog.scan([models])
    assert c.find("f3") is None
    (_, reason), = c.ignored
    assert "Qwen3-VL de taille 32" in reason


def test_flux2_reste_associe_a_qwen3(models):
    """Un Qwen3-VL de bonne taille ne trompe pas l'appariement de FLUX.2 (3 × taille)."""
    from tests.test_catalog import _flux2_bfl

    _flux2_bfl(models / "diffusion_models" / "k.safetensors", txt=96)
    _qwen(models / "text_encoders" / "qwen3vl.safetensors", hidden=32)
    _qwen(models / "text_encoders" / "qwen3.safetensors", hidden=32, vision=False)
    entry = catalog.scan([models]).find("k")
    assert entry.family == "flux2" and entry.text_encoder.name == "qwen3"


def test_qkv_fusionnes_separes():
    q, k, v = (torch.full((4, 2), float(i)) for i in range(3))
    state = split_fused_qkv({"b.attn.qkv.weight": torch.cat([q, k, v]), "x": torch.ones(1)})
    assert set(state) == {"x", "b.attn.q_proj.weight", "b.attn.k_proj.weight",
                          "b.attn.v_proj.weight"}
    assert torch.equal(state["b.attn.v_proj.weight"], v)


def test_calendrier_decale_et_img2img():
    s = flux3_klein.sigmas(4)
    assert len(s) == 5 and s[0] == pytest.approx(1.0) and s[-1] == 0.0
    shift = flux3_klein.SHIFT
    assert s[3] == pytest.approx(shift * 0.25 / (1 + (shift - 1) * 0.25))
    assert all(a > b for a, b in zip(s, s[1:], strict=False))
    assert flux3_klein.sigmas(4, strength=0.3) == pytest.approx([0.3, 0.225, 0.15, 0.075, 0])


def test_positions_des_jetons():
    ids = flux3_klein.image_ids(2, 3, l_coord=-1)
    assert ids.shape == (6, 4)
    assert ids[-1].tolist() == [0, 0.5, 1.0, -1]  # (h, w) × 0,5 ; référence sur l = −1
    assert flux3_klein.text_ids(3)[:, 3].tolist() == [0, 1, 2]


def test_empaquetage_aller_retour():
    x = torch.randn(1, 32, 8, 6)
    assert torch.equal(flux3_klein.unpatchify(flux3_klein.patchify(x)), x)


def test_noms_des_tenseurs_de_l_encodeur(models):
    _flux3(models / "diffusion_models" / "f3.safetensors")
    _qwen(models / "text_encoders" / "vl.safetensors", hidden=32)
    src = FilesSource(catalog.scan([models]).find("f3"), models)
    assert src.family == "flux3" and src.keep_layers == 33
    assert src._te_key("model.language_model.layers.3.mlp.gate_proj.weight") == \
        "model.layers.3.mlp.gate_proj.weight"
    assert src._te_key("model.visual.x") == "model.visual.x"


def test_fonctions_flux2_refusees_clairement():
    from fresque.worker import Worker

    class Engine:
        supports_flux2_only = False

    def check(engine):
        Worker._require_flux2(type("W", (), {"engine": engine})(), "Morphologie")

    with pytest.raises(flux3_klein.Flux2OnlyError, match="« Morphologie » ne fonctionne"):
        check(Engine())
    check(type("E", (), {"supports_flux2_only": True})())  # FLUX.2 : rien à redire


def test_denoise_flux3_refuse_lora_et_identite():
    engine = flux3_klein.Flux3Klein.__new__(flux3_klein.Flux3Klein)
    for kwargs, what in (({"loras": [("x", 1.0)]}, "LoRA"),
                         ({"identity": object()}, "Identité du visage")):
        with pytest.raises(flux3_klein.Flux2OnlyError, match=what):
            engine.denoise(None, width=512, height=512, steps=1, guidance=1, seed=0,
                           timings=None, **kwargs)


def test_titres_des_noeuds_propres_a_flux2():
    titles = {n["type"]: n["title"] for n in nodes.schema()["nodes"]}
    for type_ in ("LoRA", "FaceIdentity", "Morphology", "FaceDetail"):
        assert titles[type_].endswith("(FLUX.2)")
    for type_ in ("Denoise", "Upscale", "LoadModel"):
        assert "FLUX" not in titles[type_]

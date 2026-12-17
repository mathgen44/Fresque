"""LoRA FLUX 3 : reconnaissance, noms des couches, application sur un transformer FLUX 3
miniature, refus croisés FLUX.2 / FLUX 3, nœud et listes de l'éditeur — sans GPU."""

import pytest
from fastapi.testclient import TestClient

from fresque import lora, nodes
from fresque.coordinator import Coordinator, create_app
from fresque.protocol import GenerateRequest, StepKind, WorkerRegistration
from fresque.worker import Worker

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

DIM = 32  # 2 têtes × 16


def tiny_flux3():
    from diffusers import Flux3Transformer2DModel

    torch.manual_seed(0)
    return Flux3Transformer2DModel(
        in_channels=8, cond_in_channels=8, num_layers=1, num_single_layers=1,
        attention_head_dim=16, num_attention_heads=2, joint_attention_dim=24,
        mlp_ratio=3.0, axes_dims_rope=(4, 4, 4, 4)).eval()


def run(model):
    torch.manual_seed(1)
    x = torch.randn(1, 16, 8)
    img_ids = torch.zeros(16, 4)
    img_ids[:, 2] = torch.arange(16) // 4
    img_ids[:, 3] = torch.arange(16) % 4
    with torch.no_grad():
        return model(hidden_states=x, encoder_hidden_states=torch.randn(1, 4, 24),
                     timestep=torch.tensor([0.5]), img_ids=img_ids,
                     txt_ids=torch.zeros(4, 4), return_dict=False)[0]


def save(path, tensors, metadata=None):
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, path, metadata=metadata)
    return path


def bfl_lora(rank=4, fused=False):
    """LoRA aux noms d'origine de FLUX 3 (ai-toolkit, ComfyUI)."""
    torch.manual_seed(2)
    out = {}

    def add(module, in_f, out_f):
        out[f"diffusion_model.{module}.lora_A.weight"] = torch.randn(rank, in_f) * 0.5
        out[f"diffusion_model.{module}.lora_B.weight"] = torch.randn(out_f, rank) * 0.5

    for block in ("content_mode_blocks.image.0", "txt_mode_blocks.0"):
        add(f"{block}.q_proj", DIM, DIM)
        add(f"{block}.mlp_out", 3 * DIM, DIM)
    if fused:
        add("single_blocks.0.qkv", DIM, 3 * DIM)
    else:
        add("single_blocks.0.attn_out", DIM, DIM)
    return out


def flux2_lora(rank=4):
    torch.manual_seed(3)
    m = "transformer.transformer_blocks.0.attn.to_q"
    return {f"{m}.lora_A.weight": torch.randn(rank, DIM),
            f"{m}.lora_B.weight": torch.randn(DIM, rank)}


def test_noms_des_couches_flux3():
    names = lora.flux3_module_names([
        "content_mode_blocks.image.0.q_proj", "content_mode_blocks.image_cond.1.attn_out",
        "txt_mode_blocks.2.mlp_in", "single_blocks.3.mlp_out", "single_blocks.0.v_proj"])
    assert names == {
        "content_mode_blocks.image.0.q_proj": "mode_blocks.image.0.attn.to_q",
        "content_mode_blocks.image_cond.1.attn_out": "mode_blocks.image_cond.1.attn.to_out.0",
        "txt_mode_blocks.2.mlp_in": "txt_mode_blocks.2.ff.linear_in",
        "single_blocks.3.mlp_out": "single_transformer_blocks.3.ff.linear_out",
        "single_blocks.0.v_proj": "single_transformer_blocks.0.attn.to_v",
    }


def test_catalogue_reconnait_la_famille(tmp_path):
    save(tmp_path / "loras" / "f3.safetensors", bfl_lora(rank=8),
         metadata={"ss_base_model_version": "flux3"})
    save(tmp_path / "loras" / "f2.safetensors", flux2_lora())
    found = lora.scan([tmp_path])
    assert found["f3.safetensors"].family == "flux3"
    assert found["f3.safetensors"].base == "FLUX 3 Image Klein"
    assert found["f3.safetensors"].rank == 8
    assert found["f2.safetensors"].family == "flux2"


@pytest.mark.parametrize("fused", [False, True])
def test_lora_flux3_applique_puis_retire(tmp_path, fused):
    model = tiny_flux3()
    modules = dict(model.named_modules())
    path = save(tmp_path / "f3.safetensors", bfl_lora(fused=fused))
    weights = lora.load(path, family="flux3")
    assert set(weights.layers) <= set(modules)  # toutes les couches trouvées
    if fused:
        assert {"single_transformer_blocks.0.attn.to_q",
                "single_transformer_blocks.0.attn.to_v"} <= set(weights.layers)
    before = run(model)
    manager = lora.LoraManager(model, family="flux3")
    manager.apply([(path, 1.0)])
    with_lora = run(model)
    assert not torch.allclose(before, with_lora)
    manager.apply([(path, 0.5)])
    assert not torch.allclose(with_lora, run(model))
    manager.apply([])
    assert torch.equal(before, run(model))  # modèle d'origine, exactement


def test_qkv_fusionne_equivaut_aux_trois_projections(tmp_path):
    """Un LoRA à QKV fusionnés (ComfyUI) agit comme q, k, v séparés de mêmes matrices."""
    fused = bfl_lora(fused=True)
    a = fused["diffusion_model.single_blocks.0.qkv.lora_A.weight"]
    b = fused["diffusion_model.single_blocks.0.qkv.lora_B.weight"]
    split = {k: v for k, v in fused.items() if ".qkv." not in k}
    for name, chunk in zip(("q_proj", "k_proj", "v_proj"), torch.chunk(b, 3), strict=True):
        split[f"diffusion_model.single_blocks.0.{name}.lora_A.weight"] = a.clone()
        split[f"diffusion_model.single_blocks.0.{name}.lora_B.weight"] = chunk
    outputs = []
    for name, tensors in (("fused", fused), ("split", split)):
        model = tiny_flux3()
        manager = lora.LoraManager(model, family="flux3")
        manager.apply([(save(tmp_path / f"{name}.safetensors", tensors), 1.0)])
        outputs.append(run(model))
    assert torch.allclose(*outputs, atol=1e-5)


def test_lora_de_l_autre_famille_refuse(tmp_path):
    f3 = save(tmp_path / "f3.safetensors", bfl_lora())
    f2 = save(tmp_path / "f2.safetensors", flux2_lora())
    with pytest.raises(lora.LoraError, match="prévu pour FLUX.2"):
        lora.load(f2, family="flux3")
    with pytest.raises(lora.LoraError, match="prévu pour FLUX 3"):
        lora.load(f3, family="flux2")


def test_noeud_lora_flux3():
    titles = {n["type"]: n for n in nodes.schema(
        {"loras": ["a.safetensors"], "loras_flux3": ["f3.safetensors"]})["nodes"]}
    assert titles["LoRAFlux3"]["title"] == "LoRA (FLUX 3)"
    assert titles["LoRAFlux3"]["widgets"][0]["options"] == ["f3.safetensors"]
    assert titles["LoRA"]["widgets"][0]["options"] == ["a.safetensors"]
    spec = nodes.REGISTRY["LoRAFlux3"]
    out = spec.build("l", modele=nodes.Model("flux3-image-klein"), lora="f3.safetensors",
                     force=0.7)
    assert out["modele"].loras == (("f3.safetensors", 0.7),)


def test_listes_de_lora_separees_dans_l_editeur(tmp_path):
    files = {
        "f2.safetensors": lora.LoraFile("f2.safetensors", tmp_path / "f2", None, 4),
        "f3.safetensors": lora.LoraFile("f3.safetensors", tmp_path / "f3",
                                        "FLUX 3 Image Klein", 4, family="flux3"),
    }
    with TestClient(create_app(Coordinator(), workflows_dir=tmp_path)) as client:
        reg = WorkerRegistration(name="pc", roles=list(StepKind),
                                 model=GenerateRequest(prompt="x").model)
        w = Worker("", reg, None, client=client, loras_provider=lambda: dict(files))
        w.base = ""
        w.register()
        assert w._lora_paths["f3.safetensors"] == tmp_path / "f3"
        specs = {n["type"]: n for n in client.get("/v1/nodes").json()["nodes"]}
        assert specs["LoRA"]["widgets"][0]["options"] == ["f2.safetensors"]
        assert specs["LoRAFlux3"]["widgets"][0]["options"] == ["f3.safetensors"]

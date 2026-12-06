"""LoRA : catalogue, lecture des formats courants, application par crochets, nœud et
répartition — sur un transformer FLUX.2 miniature, sans GPU."""

import asyncio

import pytest

from fresque import lora
from fresque.coordinator import Coordinator
from fresque.protocol import GenerateRequest, LoraSpec, StepKind, WorkerRegistration

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

DIM = 32  # 2 têtes × 16


def tiny_transformer():
    from diffusers import Flux2Transformer2DModel

    torch.manual_seed(0)
    return Flux2Transformer2DModel(
        patch_size=1, in_channels=8, out_channels=8, num_layers=1, num_single_layers=1,
        attention_head_dim=16, num_attention_heads=2, joint_attention_dim=24,
        timestep_guidance_channels=32, axes_dims_rope=(4, 4, 4, 4)).eval()


def run(model):
    torch.manual_seed(1)
    x = torch.randn(1, 16, 8)
    ctx = torch.randn(1, 4, 24)
    img_ids = torch.zeros(1, 16, 4)
    img_ids[0, :, 2] = torch.arange(16) // 4
    img_ids[0, :, 3] = torch.arange(16) % 4
    with torch.no_grad():
        return model(hidden_states=x, encoder_hidden_states=ctx, timestep=torch.tensor([0.5]),
                     img_ids=img_ids, txt_ids=torch.zeros(1, 4, 4),
                     guidance=torch.tensor([1.0]), return_dict=False)[0]


def save(path, tensors, metadata=None):
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, path, metadata=metadata)
    return path


def diffusers_lora(rank=4, dim=DIM):
    torch.manual_seed(2)
    out = {}
    for m in ("transformer_blocks.0.attn.to_q", "transformer_blocks.0.attn.to_v",
              "single_transformer_blocks.0.attn.to_out"):
        in_f = dim if not m.endswith("to_out") else dim * 4  # attention + MLP (3×)
        out[f"transformer.{m}.lora_A.weight"] = torch.randn(rank, in_f) * 0.5
        out[f"transformer.{m}.lora_B.weight"] = torch.randn(dim, rank) * 0.5
    return out


def comfy_lora(rank=4):
    """Format ComfyUI / ai-toolkit : noms BFL, qkv fusionnés."""
    torch.manual_seed(3)
    return {
        "diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight": torch.randn(rank, DIM),
        "diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight": torch.randn(3 * DIM, rank),
    }


def test_catalogue_et_modele_de_base(tmp_path):
    save(tmp_path / "loras" / "style" / "a.safetensors", diffusers_lora())
    save(tmp_path / "loras" / "neuf.safetensors", diffusers_lora(dim=4096))
    save(tmp_path / "loras" / "pas_un_lora.safetensors", {"poids": torch.zeros(2)})
    found = lora.scan([tmp_path])
    assert set(found) == {"style/a.safetensors", "neuf.safetensors", "pas_un_lora.safetensors"}
    assert found["neuf.safetensors"].base == "FLUX.2 Klein 9B"
    assert found["style/a.safetensors"].rank == 4
    assert found["pas_un_lora.safetensors"].problem
    assert lora.available([tmp_path]) == ["neuf.safetensors", "style/a.safetensors"]


@pytest.mark.parametrize("make", [diffusers_lora, comfy_lora])
def test_lora_applique_puis_retire(tmp_path, make):
    model = tiny_transformer()
    base = run(model)
    path = save(tmp_path / "l.safetensors", make())
    manager = lora.LoraManager(model)
    manager.apply([(path, 1.0)])
    once = run(model)
    assert not torch.allclose(once, base)
    manager.apply([(path, 1.0)])  # même liste : rien n'est refait
    assert len(manager._handles) > 0 and torch.allclose(run(model), once)
    manager.apply([(path, 2.0)])
    assert not torch.allclose(run(model), once)
    manager.apply([])
    assert torch.equal(run(model), base)  # modèle d'origine, au bit près


def test_force_et_alpha(tmp_path):
    """Un LoRA linéaire : force 0,5 avec alpha = rang/2 équivaut à force 0,25 sans alpha."""
    model = tiny_transformer()
    tensors = diffusers_lora()
    plain = save(tmp_path / "plain.safetensors", tensors)
    with_alpha = dict(tensors)
    for key in [k for k in tensors if k.endswith("lora_A.weight")]:
        with_alpha[key.replace(".lora_A.weight", ".alpha")] = torch.tensor(2.0)
    halved = save(tmp_path / "alpha.safetensors", with_alpha)
    w_plain = lora.load(plain)
    w_alpha = lora.load(halved)
    assert {s for *_, s in w_plain.layers.values()} == {1.0}
    assert {s for *_, s in w_alpha.layers.values()} == {0.5}
    manager = lora.LoraManager(model)
    manager.apply([(halved, 1.0)])
    a = run(model)
    manager.apply([(plain, 0.5)])
    assert torch.allclose(run(model), a, atol=1e-5)


def test_lora_d_un_autre_modele_refuse(tmp_path):
    path = save(tmp_path / "9b.safetensors", diffusers_lora(dim=4096))
    with pytest.raises(lora.LoraError, match="incompatible"):
        lora.LoraManager(tiny_transformer()).apply([(path, 1.0)])


def test_noeud_lora_enchaine_et_requete():
    from test_workflow import basic

    from fresque.workflow import CompileError, Workflow, compile_workflow

    wf = basic()
    wf["nodes"]["l1"] = {"type": "LoRA", "widgets": {"lora": "style/a.safetensors", "force": 0.8},
                         "inputs": {"modele": {"node": "1", "output": "modele"}}}
    wf["nodes"]["l2"] = {"type": "LoRA", "widgets": {"lora": "b.safetensors", "force": -0.5},
                         "inputs": {"modele": {"node": "l1", "output": "modele"}}}
    wf["nodes"]["l3"] = {"type": "LoRA", "widgets": {"lora": "c.safetensors", "force": 0},
                         "inputs": {"modele": {"node": "l2", "output": "modele"}}}
    wf["nodes"]["2"]["inputs"]["modele"] = {"node": "l3", "output": "modele"}
    req = next(iter(compile_workflow(Workflow.model_validate(wf)).values())).requests[0]
    assert [(s.name, s.strength) for s in req.loras] == [
        ("style/a.safetensors", 0.8), ("b.safetensors", -0.5)]  # force 0 : ignoré
    wf["nodes"]["l1"]["widgets"]["lora"] = ""
    with pytest.raises(CompileError, match="aucun LoRA"):
        compile_workflow(Workflow.model_validate(wf))


def test_seuls_les_workers_qui_ont_le_lora_debruitent():
    async def scenario():
        c = Coordinator()
        model = GenerateRequest(prompt="x").model
        c.register(WorkerRegistration(name="sans", roles=list(StepKind), model=model))
        c.register(WorkerRegistration(name="avec", roles=list(StepKind), model=model,
                                      loras=["style/a.safetensors"]))
        job = c.submit(GenerateRequest(prompt="p", loras=[LoraSpec(name="style/a.safetensors")]))
        enc = await c.lease("sans", 0.05)  # l'encodage n'a pas besoin du LoRA
        assert enc is not None and enc.job_id == job.id
        c.complete("sans", enc.id, b"E", 0.1)
        assert await c.lease("sans", 0.05) is None
        den = await c.lease("avec", 0.05)
        assert den.kind == StepKind.DENOISE
    asyncio.run(scenario())


def test_lora_avec_chargement_par_blocs(tmp_path):
    """VRAM insuffisante : poids chargés bloc par bloc (accelerate, device « meta »)."""
    from accelerate import cpu_offload

    path = save(tmp_path / "l.safetensors", diffusers_lora())
    reference = tiny_transformer()
    lora.LoraManager(reference).apply([(path, 1.0)])
    expected = run(reference)

    model = tiny_transformer()
    cpu_offload(model, execution_device=torch.device("cpu"))
    assert next(model.parameters()).device.type == "meta"
    manager = lora.LoraManager(model)
    manager.apply([(path, 1.0)])
    assert torch.allclose(run(model), expected, atol=1e-5)
    assert all(i["vram_mib"] == 0 for i in manager.memory())

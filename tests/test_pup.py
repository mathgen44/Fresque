"""« Prompt upsampler » (pup) de FLUX 3 : conversion des GGUF de llama.cpp, tokenizer,
format des messages de BFL, catalogue, et passage du prompt réécrit dans Fresque."""

import io
import struct

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from test_distributed import FakeEngine
from test_gguf import TYPE_ID, _string

from fresque import catalog as cat
from fresque import gguf
from fresque.coordinator import Coordinator, create_app, safetensors_metadata
from fresque.pipelines import pup
from fresque.protocol import GenerateRequest, StepKind, WorkerRegistration
from fresque.worker import UpsamplerError, Worker, tensor_to_bytes

# --- Écriture de GGUF synthétiques ----------------------------------------------------


def _kv(key: str, value) -> bytes:
    """Clé de métadonnées GGUF : chaîne, entier, réel, booléen ou tableau."""
    out = _string(key)
    if isinstance(value, bool):
        return out + struct.pack("<I?", 7, value)
    if isinstance(value, int):
        return out + struct.pack("<II", 4, value)
    if isinstance(value, float):
        return out + struct.pack("<If", 6, value)
    if isinstance(value, str):
        return out + struct.pack("<I", 8) + _string(value)
    first = value[0]
    if isinstance(first, str):
        return out + struct.pack("<IIQ", 9, 8, len(value)) + b"".join(map(_string, value))
    if isinstance(first, bool):
        return out + struct.pack("<IIQ", 9, 7, len(value)) + struct.pack(
            f"<{len(value)}?", *value)
    if isinstance(first, float):
        return out + struct.pack("<IIQ", 9, 6, len(value)) + struct.pack(
            f"<{len(value)}f", *value)
    return out + struct.pack("<IIQ", 9, 5, len(value)) + struct.pack(f"<{len(value)}i", *value)


def write(path, meta: dict, tensors: dict) -> None:
    """GGUF en F32 : `tensors` nom → tableau (forme PyTorch)."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta) + 1)
    head += _kv("general.alignment", 32) + b"".join(_kv(k, v) for k, v in meta.items())
    data, infos = b"", b""
    for name, value in tensors.items():
        value = np.ascontiguousarray(value, dtype=np.float32)
        data += b"\0" * (-len(data) % 32)
        infos += _string(name) + struct.pack("<I", value.ndim)
        infos += b"".join(struct.pack("<Q", d) for d in reversed(value.shape))
        infos += struct.pack("<IQ", TYPE_ID["F32"], len(data))
        data += value.tobytes()
    head += infos
    head += b"\0" * (-len(head) % 32)
    path.write_bytes(head + data)


def byte_tokens() -> list[str]:
    """Les 256 octets à la façon de GPT-2 (BPE sur octets)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for _, c in sorted(zip(bs, cs, strict=True))]


SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>",
            "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
TEMPLATE = (
    "{%- for m in messages %}<|im_start|>{{ m.role }}\n"
    "{%- if m.content is string %}{{ m.content }}{%- else %}"
    "{%- for c in m.content %}{%- if c.type == 'image' %}"
    "<|vision_start|><|image_pad|><|vision_end|>{%- else %}{{ c.text }}{%- endif %}"
    "{%- endfor %}{%- endif %}<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}")
TOKENS = byte_tokens() + ["he", "hel", "<think>"] + SPECIALS
TOKEN_TYPES = [1] * 258 + [4] + [3] * len(SPECIALS)

# Qwen3.5 miniature : 4 couches (3 à delta net, 1 d'attention), 2 têtes K pour 4 têtes V
# (l'ordre des têtes V compte), vision d'un bloc.
TEXT = dict(vocab_size=len(TOKENS), hidden_size=64, intermediate_size=96,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=4, rms_norm_eps=1e-6,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                             "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 0],
                             "mrope_interleaved": True})
VISION = dict(depth=1, hidden_size=32, intermediate_size=48, num_heads=2, patch_size=16,
              spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=64,
              num_position_embeddings=16)


def tiny_model():
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    torch.manual_seed(0)
    ids = {t: TOKENS.index(t) for t in SPECIALS}
    config = Qwen3_5Config(
        text_config=TEXT, vision_config=VISION, image_token_id=ids["<|image_pad|>"],
        video_token_id=ids["<|video_pad|>"], vision_start_token_id=ids["<|vision_start|>"],
        vision_end_token_id=ids["<|vision_end|>"])
    model = Qwen3_5ForConditionalGeneration(config).eval()
    with torch.no_grad():  # normes non triviales (initialisées à 0 ou 1)
        for name, p in model.named_parameters():
            if "norm" in name or name.endswith(("A_log", "dt_bias")):
                p.add_(torch.randn_like(p) * 0.1)
    return model


def tiled(x, dim, k, r, d):
    """`_reorder_v_heads` de llama.cpp : têtes V groupées → en tuiles."""
    shape = list(x.shape)
    x = x.reshape(*shape[:dim], k, r, d, *shape[dim + 1:])
    return x.transpose(dim, dim + 1).reshape(shape)


def to_llama_cpp(model) -> tuple[dict, dict]:
    """Conversion de convert_hf_to_gguf.py (Qwen3_5TextModel et Qwen3VLVisionModel),
    écrite d'après llama.cpp pour vérifier que Fresque sait l'inverser."""
    text_names = {v: k for k, v in pup._TEXT_LAYER.items()}
    k, r, dk, dv = 2, 2, 8, 8
    text, vision = {}, {}
    for name, p in model.state_dict().items():
        t = p.detach().float()
        if name.startswith("model.visual."):
            rest = name.removeprefix("model.visual.")
            if rest == "patch_embed.proj.weight":
                vision["v.patch_embd.weight"] = t[:, :, 0].numpy()
                vision["v.patch_embd.weight.1"] = t[:, :, 1].numpy()
                continue
            glob = {v: k2 for k2, v in pup._VISION_GLOBAL.items()}
            if rest in glob:
                vision[glob[rest]] = t.numpy()
                continue
            _, n, *part = rest.split(".")
            kind = part.pop()
            gname = {v: k2 for k2, v in pup._VISION_LAYER.items()}[".".join(part)]
            vision[f"v.blk.{n}.{gname}.{kind}"] = t.numpy()
            continue
        if name == "lm_head.weight":
            text["output.weight"] = t.numpy()
            continue
        rest = name.removeprefix("model.language_model.")
        if rest == "embed_tokens.weight":
            text["token_embd.weight"] = t.numpy()
            continue
        if rest == "norm.weight":
            text["output_norm.weight"] = (t + 1).numpy()
            continue
        _, n, sub = rest.split(".", 2)
        part = text_names[sub]
        if part in pup._SHIFTED:
            t = t + 1
        if part == "ssm_a":
            t = -torch.exp(t)
        if part == "ssm_conv1d.weight":
            t = t.squeeze(1)
        if part in ("attn_qkv.weight", "ssm_conv1d.weight"):
            t = torch.cat([t[:2 * k * dk], tiled(t[2 * k * dk:], 0, k, r, dv)])
        elif part == "attn_gate.weight":
            t = tiled(t, 0, k, r, dv)
        elif part in ("ssm_alpha.weight", "ssm_beta.weight", "ssm_a", "ssm_dt.bias"):
            t = tiled(t, 0, k, r, 1)
        elif part == "ssm_out.weight":
            t = tiled(t, 1, k, r, dv)
        text[f"blk.{n}.{part}"] = t.numpy()
    return text, vision


def write_pup(directory, model=None, text_name="pup-test-Q8_0.gguf",
              vision_name="mmproj-pup-test-F16.gguf"):
    """GGUF de texte (qwen35) et de vision (mmproj) d'un Qwen3.5 miniature."""
    model = model or tiny_model()
    text, vision = to_llama_cpp(model)
    a = "qwen35"
    meta = {
        "general.architecture": a, f"{a}.block_count": 4, f"{a}.context_length": 4096,
        f"{a}.embedding_length": 64, f"{a}.feed_forward_length": 96,
        f"{a}.attention.head_count": 4, f"{a}.attention.head_count_kv": 2,
        f"{a}.attention.key_length": 16, f"{a}.attention.value_length": 16,
        f"{a}.rope.dimension_sections": [1, 1, 0, 0], f"{a}.rope.freq_base": 10000.0,
        f"{a}.rope.dimension_count": 4, f"{a}.attention.layer_norm_rms_epsilon": 1e-6,
        f"{a}.ssm.conv_kernel": 4, f"{a}.ssm.state_size": 8, f"{a}.ssm.group_count": 2,
        f"{a}.ssm.time_step_rank": 4, f"{a}.ssm.inner_size": 32,
        f"{a}.attention.recurrent_layers": [True, True, True, False],
        f"{a}.full_attention_interval": 4,
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen35",
        "tokenizer.ggml.tokens": TOKENS, "tokenizer.ggml.token_type": TOKEN_TYPES,
        "tokenizer.ggml.merges": ["h e", "he l"],
        "tokenizer.ggml.eos_token_id": TOKENS.index("<|im_end|>"),
        "tokenizer.ggml.padding_token_id": TOKENS.index("<|endoftext|>"),
        "tokenizer.chat_template": TEMPLATE,
    }
    vmeta = {"general.architecture": "clip", "clip.projector_type": "qwen3vl_merger",
             "clip.has_vision_encoder": True, "clip.vision.projection_dim": 64,
             "clip.vision.image_size": 64, "clip.vision.patch_size": 16,
             "clip.vision.embedding_length": 32, "clip.vision.feed_forward_length": 48,
             "clip.vision.block_count": 1, "clip.vision.attention.head_count": 2,
             "clip.vision.spatial_merge_size": 2}
    directory.mkdir(parents=True, exist_ok=True)
    write(directory / text_name, meta, text)
    write(directory / vision_name, vmeta, vision)
    return model, directory / text_name, directory / vision_name


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return write_pup(tmp_path_factory.mktemp("pup"))


# --- Conversion ------------------------------------------------------------------------


def test_lecture_des_tableaux_de_chaines(tiny):
    _, text, _ = tiny
    arrays = gguf.string_arrays(text, ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type",
                                       "tokenizer.ggml.merges"))
    assert arrays["tokenizer.ggml.tokens"] == TOKENS
    assert arrays["tokenizer.ggml.token_type"] == TOKEN_TYPES
    assert arrays["tokenizer.ggml.merges"] == ["h e", "he l"]
    assert gguf.read(text)[0]["tokenizer.ggml.tokens"] is None  # toujours sauté par read


def test_inversion_des_tenseurs_de_llama_cpp():
    """Têtes V : l'inverse de la remise en tuiles de llama.cpp redonne l'ordre groupé."""
    x = torch.arange(2 * 3 * 4 * 5).reshape(2 * 3 * 4, 5).float()
    assert torch.equal(pup.grouped_v_heads(tiled(x, 0, 2, 3, 4), 0, 2, 3, 4), x)
    y = torch.arange(5 * 24).reshape(5, 24).float()
    assert torch.equal(pup.grouped_v_heads(tiled(y, 1, 2, 3, 4), 1, 2, 3, 4), y)
    cfg = {"linear_num_key_heads": 1, "linear_num_value_heads": 1,
           "linear_key_head_dim": 2, "linear_value_head_dim": 2}
    name, a_log = pup.text_tensor("blk.0.ssm_a", -np.exp(np.array([0.5, -1.0],
                                                               np.float32)), cfg)
    assert name.endswith("linear_attn.A_log")
    assert torch.allclose(a_log, torch.tensor([0.5, -1.0]))
    name, w = pup.text_tensor("blk.3.attn_q_norm.weight", np.array([1.25], np.float32), cfg)
    assert name.endswith("self_attn.q_norm.weight") and w.item() == 0.25
    name, w = pup.text_tensor("blk.0.ssm_norm.weight", np.array([0.9], np.float32), cfg)
    assert name.endswith("linear_attn.norm.weight") and w.item() == pytest.approx(0.9)
    assert pup.text_tensor("blk.0.inconnu.weight", np.zeros(1, np.float32), cfg) is None


def test_config_depuis_les_metadonnees(tiny):
    _, text, vision = tiny
    tok = pup.tokenizer_from_gguf(text)
    config = pup.build_config(text, vision, tok)
    t = config.text_config
    assert (t.hidden_size, t.num_hidden_layers, t.vocab_size) == (64, 4, len(TOKENS))
    assert t.layer_types == ["linear_attention"] * 3 + ["full_attention"]
    assert (t.linear_num_key_heads, t.linear_num_value_heads) == (2, 4)
    assert t.rope_parameters["partial_rotary_factor"] == 0.25
    assert config.vision_config.num_position_embeddings == 16
    assert config.image_token_id == TOKENS.index("<|image_pad|>")
    assert config.eos_token_id == [TOKENS.index("<|im_end|>"), TOKENS.index("<|endoftext|>")]


def test_poids_identiques_a_ceux_d_origine(tiny):
    """HF → llama.cpp (référence) → Fresque : mêmes poids et mêmes sorties."""
    model, text, vision = tiny
    tok = pup.tokenizer_from_gguf(text)
    config = pup.build_config(text, vision, tok)
    loaded = pup.empty_model(config)
    pup.load_weights(loaded, text, vision, config.text_config.to_dict())
    loaded.eval()
    ref = model.state_dict()
    got = loaded.state_dict()
    for name, value in ref.items():
        assert torch.allclose(got[name].float(), value.float().to(torch.bfloat16).float(),
                              atol=1e-6), name
    ids = torch.tensor([[1, 5, 9, 33, 70, 200, 12, 3]])
    with torch.no_grad():
        a = model.to(torch.bfloat16)(input_ids=ids).logits
        b = loaded(input_ids=ids).logits
    assert torch.allclose(a.float(), b.float(), atol=1e-2)
    model.float()


def test_table_des_jetons_reste_en_ram(tiny):
    """`model.to(...)` ne déplace ni ne convertit la table des jetons (VRAM des cartes de
    8 Go) ; ses sorties suivent l'appareil des jetons, et le modèle répond pareil."""
    model, text, vision = tiny
    tok = pup.tokenizer_from_gguf(text)
    config = pup.build_config(text, vision, tok)
    loaded = pup.empty_model(config)
    pup.load_weights(loaded, text, vision, config.text_config.to_dict())
    loaded.eval()
    ids = torch.tensor([[1, 5, 9, 33, 70]])
    with torch.no_grad():
        before = loaded(input_ids=ids).logits
        loaded.to(torch.float32)
        emb = loaded.get_input_embeddings()
        assert emb.weight.dtype == torch.bfloat16 and emb.weight.device.type == "cpu"
        assert loaded.lm_head.weight.dtype == torch.float32
        loaded.to(torch.bfloat16)
        assert torch.equal(loaded(input_ids=ids).logits, before)
        if torch.cuda.is_available():
            loaded.to("cuda")
            assert emb.weight.device.type == "cpu"
            assert emb(ids.to("cuda")).device.type == "cuda"
            loaded.to("cpu")


def test_poids_absents_ou_de_mauvaise_forme(tmp_path, tiny):
    model, text, vision = tiny
    tok = pup.tokenizer_from_gguf(text)
    config = pup.build_config(text, vision, tok)
    with pytest.raises(ValueError, match="absents"):  # vision demandée, mmproj vide
        empty = tmp_path / "vide.gguf"
        write(empty, {"general.architecture": "clip"}, {})
        pup.load_weights(pup.empty_model(config), text, empty,
                         config.text_config.to_dict())


def test_tokenizer_reconstruit(tiny):
    _, text, _ = tiny
    tok = pup.tokenizer_from_gguf(text)
    ids = tok("hello", add_special_tokens=False)["input_ids"]
    assert ids[0] == TOKENS.index("hel")  # fusions BPE appliquées
    for s in ("café ✓ 12", "Ligne 1\nligne 2  "):
        assert tok.decode(tok(s, add_special_tokens=False)["input_ids"]) == s
    special = tok("<|im_start|>user<|im_end|>", add_special_tokens=False)["input_ids"]
    assert special[0] == TOKENS.index("<|im_start|>")
    assert special[-1] == TOKENS.index("<|im_end|>")
    assert tok.decode(special, skip_special_tokens=True) == "user"
    assert tok.eos_token == "<|im_end|>" and tok.pad_token == "<|endoftext|>"


def test_entrees_avec_images_et_generation(tiny):
    """Upsampler complet sur le CPU (BF16) : images remplacées par leurs jetons, positions
    multimodales, génération gloutonne."""
    _, text, vision = tiny
    up = pup.PromptUpsampler(text, vision, fmt="bf16", device="cpu")
    image = Image.new("RGB", (300, 200), (200, 30, 30))
    inputs = up.inputs("rends-la bleue", [image, image])
    grid = inputs["image_grid_thw"]
    pad = TOKENS.index("<|image_pad|>")
    assert int((inputs["input_ids"] == pad).sum()) == int(grid.prod(-1).sum()) // 4
    assert torch.equal(inputs["mm_token_type_ids"].bool(), inputs["input_ids"] == pad)
    with torch.no_grad():
        out = up.model(**{k: (v.to(torch.bfloat16) if k == "pixel_values" else v)
                          for k, v in inputs.items()})
    assert out.logits.shape[:2] == inputs["input_ids"].shape
    # Génération : la sortie est du texte décodé, ou l'erreur claire d'une réponse vide.
    try:
        caption = up("un chat", width=1024, height=768, max_new_tokens=4)
        assert isinstance(caption, str)
    except RuntimeError as exc:
        assert "vide" in str(exc)
    assert up.last_stats["new_tokens"] <= 4
    up.offload()
    assert not up.on_device or up.device == "cpu"


def test_sans_vision_l_edition_est_refusee(tiny):
    _, text, _ = tiny
    up = pup.PromptUpsampler(text, None, fmt="bf16", device="cpu")
    assert up.model.model.visual is None
    with pytest.raises(ValueError, match="mmproj"):
        up.inputs("x", [Image.new("RGB", (64, 64))])


def test_cache_des_poids_quantifies(tmp_path, tiny, monkeypatch):
    """Deuxième chargement : depuis cache/quantized, sans relire les GGUF."""
    _, text, vision = tiny
    calls = []
    import fresque.quantize as q

    real = q.quantize_module

    def fake_quantize(module, fmt, device="cuda", skip=q.SKIP):
        calls.append((fmt, skip))
        real(module, "bf16", device)

    monkeypatch.setattr(q, "quantize_module", fake_quantize)
    first = pup.PromptUpsampler(text, vision, fmt="int8wo", quant_cache_dir=tmp_path,
                                device="cpu")
    assert not first.from_cache and calls == [("int8wo", pup.QUANT_SKIP)]
    assert list(tmp_path.rglob("upsampler-int8wo-*.pt"))
    monkeypatch.setattr(pup.gguf, "tensor_values",
                        lambda *a, **k: pytest.fail("GGUF relu malgré le cache"))
    second = pup.PromptUpsampler(text, vision, fmt="int8wo", quant_cache_dir=tmp_path,
                                 device="cpu")
    assert second.from_cache and len(calls) == 1
    a = first.model.state_dict()
    b = second.model.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


# --- Usage de BFL -------------------------------------------------------------------------


def test_messages_au_format_de_bfl():
    prompts = pup.system_prompts()
    assert set(prompts) == set(pup.MODES)
    t2i = pup.messages("un chat", 0, 1920, 1080)
    assert t2i[0] == {"role": "system", "content": prompts["t2i"]}
    assert t2i[1]["content"] == "TARGET CANVAS: 16:9\nun chat"
    i2i = pup.messages("rends-la bleue", 2)
    assert i2i[0]["content"] == prompts["i2i"]
    content = i2i[1]["content"]
    assert content[:2] == [{"type": "image"}, {"type": "image"}]  # images d'abord
    assert content[2]["text"] == (
        "Reference images follow in order (the first image, the second image, ...).\n"
        "User request: rends-la bleue\nOutput the caption.")
    assert pup.mode_for([]) == "t2i" and pup.mode_for([object()]) == "i2i"
    assert pup.PRESENCE_PENALTY == {"t2i": 1.5, "i2i": 0.0}


@pytest.mark.parametrize(("size", "count", "expected"), [
    ((1024, 1024), 1, (1024, 1024)),
    ((4000, 3000), 1, (1152, 864)),
    ((4000, 3000), 2, (832, 608)),
    ((4000, 3000), 3, (576, 416)),
    ((500, 333), 1, (512, 320)),
])
def test_taille_des_references(size, count, expected):
    w, h = pup.reference_size(*size, count)
    assert (w, h) == expected
    assert w % 32 == 0 and h % 32 == 0 and w * h <= pup.max_reference_pixels(count)


def test_reference_trop_allongee_et_transparente():
    with pytest.raises(ValueError, match="allongée"):
        pup.reference_size(10000, 40, 1)
    rgba = Image.new("RGBA", (100, 50), (0, 0, 0, 0))
    out = pup.prepare_reference(rgba, 1)
    assert out.mode == "RGB" and out.size == (96, 64)
    assert out.getpixel((50, 25))[0] > 240  # fond blanc sous la transparence


def test_penalite_de_presence_sur_les_jetons_produits_seulement():
    penalty = pup.PresencePenalty(1.5, prompt_length=2)
    ids = torch.tensor([[4, 5, 1, 1, 3]])
    scores = torch.zeros(1, 6)
    out = penalty(ids, scores)
    assert out.tolist() == [[0.0, -1.5, 0.0, -1.5, 0.0, 0.0]]  # 4 et 5 : prompt
    assert torch.equal(pup.PresencePenalty(0.0, 2)(ids, scores), scores)


# --- Catalogue ----------------------------------------------------------------------------


def test_catalogue_detecte_le_pup_et_sa_vision(tmp_path, tiny):
    import shutil

    _, text, vision = tiny
    root = tmp_path / "models"
    (root / "diffusion_models").mkdir(parents=True)
    (root / "text_encoders").mkdir(parents=True)
    shutil.copy(text, root / "diffusion_models" / text.name)
    shutil.copy(vision, root / "text_encoders" / vision.name)
    found = cat.scan([root])
    assert len(found.upsamplers) == 1
    up = found.upsampler
    assert up.path.name == text.name and up.vision.name == vision.name
    assert "édition" in up.describe()
    assert not found.ignored  # plus « ignoré » comme modèle ou encodeur


def test_dossier_dedie_et_vision_seule(tmp_path, tiny):
    import shutil

    _, text, vision = tiny
    root = tmp_path / "models"
    (root / "prompt_upsamplers").mkdir(parents=True)
    (root / "text_encoders").mkdir(parents=True)
    shutil.copy(vision, root / "text_encoders" / vision.name)
    found = cat.scan([root])
    assert not found.upsamplers
    assert [p.name for p, _ in found.ignored] == [vision.name]
    shutil.copy(text, root / "prompt_upsamplers" / text.name)
    found = cat.scan([root])
    assert found.upsampler.vision is not None and not found.ignored
    (root / "text_encoders" / vision.name).unlink()
    assert "texte → image seulement" in cat.scan([root]).upsampler.describe()


# --- Dans Fresque : worker, coordinateur, éditeur ---------------------------------------


class FakeUpsampler:
    def __init__(self):
        self.calls = []
        self.offloaded = 0
        self.last_stats = {"new_tokens": 7}

    def __call__(self, prompt, images, *, width=None, height=None):
        self.calls.append((prompt, len(images), width, height))
        return f"A detailed caption of: {prompt} ({len(images)} ref.)"

    def offload(self):
        self.offloaded += 1


class EditEngine(FakeEngine):
    def __init__(self):
        super().__init__()
        self.prompts = []

    def encode(self, prompt, timings):
        self.prompts.append(prompt)
        return super().encode(prompt, timings)

    def denoise(self, embeds, *, images=None, **kw):
        return super().denoise(embeds, **kw)


def make_worker(client, factory):
    reg = WorkerRegistration(name="pc", roles=list(StepKind),
                             model=GenerateRequest(prompt="x").model)
    w = Worker("", reg, EditEngine(), lease_wait_s=0.2, client=client,
               upsampler_factory=factory)
    w.base = ""
    w.register()
    return w


def test_prompt_enrichi_de_bout_en_bout_via_http():
    fake = FakeUpsampler()
    with TestClient(create_app(Coordinator())) as client:
        w = make_worker(client, lambda: fake)
        job = client.post("/v1/jobs", json={"prompt": "un chat", "enhance_prompt": True,
                                            "width": 1024, "height": 768,
                                            "enhanced_prompt": "triche"}).json()
        assert job["request"]["enhanced_prompt"] is None  # rempli par Fresque seulement
        for _ in range(3):
            assert w.run_once()
        view = client.get(f"/v1/jobs/{job['id']}").json()
        assert view["state"] == "done"
        expected = "A detailed caption of: un chat (0 ref.)"
        assert view["request"]["enhanced_prompt"] == expected
        assert view["request"]["prompt"] == "un chat"
        assert w.engine.prompts == [expected]  # FLUX a reçu le prompt réécrit
        assert fake.calls == [("un chat", 0, 1024, 768)] and fake.offloaded == 1
        assert w.engine.released >= 1  # VRAM rendue avant le pup
        png = Image.open(io.BytesIO(client.get(view["image_url"]).content))
        assert expected in png.info["fresque"] and '"enhance_prompt": true' in png.info["fresque"]
        # Même prompt : réécriture gardée en cache.
        job2 = client.post("/v1/jobs", json={"prompt": "un chat", "enhance_prompt": True,
                                             "width": 1024, "height": 768, "seed": 5}).json()
        for _ in range(3):
            assert w.run_once()
        assert len(fake.calls) == 1
        assert client.get(f"/v1/jobs/{job2['id']}").json()["request"]["enhanced_prompt"] \
            == expected


def test_edition_avec_references_et_sans_option():
    fake = FakeUpsampler()
    with TestClient(create_app(Coordinator())) as client:
        w = make_worker(client, lambda: fake)
        buf = io.BytesIO()
        Image.new("RGB", (64, 48), (10, 20, 30)).save(buf, "PNG")
        image_id = client.post("/v1/uploads?name=r.png", content=buf.getvalue()).json()["id"]
        job = client.post("/v1/jobs", json={"prompt": "rends-la bleue", "images": [image_id],
                                            "enhance_prompt": True}).json()
        for _ in range(3):
            assert w.run_once()
        assert fake.calls == [("rends-la bleue", 1, None, None)]  # mode i2i, sans taille
        assert client.get(f"/v1/jobs/{job['id']}").json()["request"]["enhanced_prompt"]
        plain = client.post("/v1/jobs", json={"prompt": "abc"}).json()
        for _ in range(3):
            assert w.run_once()
        assert len(fake.calls) == 1
        assert client.get(f"/v1/jobs/{plain['id']}").json()["request"]["enhanced_prompt"] \
            is None


def test_pup_absent_echec_sans_nouvel_essai():
    def missing():
        raise UpsamplerError("pup introuvable")

    with TestClient(create_app(Coordinator())) as client:
        w = make_worker(client, missing)
        job = client.post("/v1/jobs", json={"prompt": "x", "enhance_prompt": True}).json()
        assert w.run_once()
        view = client.get(f"/v1/jobs/{job['id']}").json()
        assert view["state"] == "failed" and "pup introuvable" in view["error"]


def test_metadonnees_des_embeddings():
    data = tensor_to_bytes(torch.zeros(1, 2), {"enhanced_prompt": "é ✓"})
    assert safetensors_metadata(data) == {"enhanced_prompt": "é ✓"}
    assert safetensors_metadata(tensor_to_bytes(torch.zeros(1))) == {}
    assert safetensors_metadata(b"abc") == {}


def test_option_du_noeud_encodage_du_prompt(tmp_path):
    from test_workflow import basic

    from fresque import nodes
    from fresque.workflow import Workflow, compile_workflow

    spec = next(n for n in nodes.schema({"models": []})["nodes"]
                if n["type"] == "EncodePrompt")
    toggle = next(w for w in spec["widgets"] if w["name"] == "enrichir")
    assert toggle["default"] is False
    graph = basic()
    assert not compile_workflow(Workflow.model_validate(graph))["5"].requests[0].enhance_prompt
    graph["nodes"]["2"]["widgets"]["enrichir"] = True
    assert compile_workflow(Workflow.model_validate(graph))["5"].requests[0].enhance_prompt

    fake = FakeUpsampler()
    app = create_app(Coordinator(), workflows_dir=tmp_path)
    with TestClient(app) as client:
        w = make_worker(client, lambda: fake)
        run = client.post("/v1/runs", json=graph).json()
        for _ in range(3):
            assert w.run_once()
        view = client.get(f"/v1/runs/{run['id']}").json()
        assert view["nodes"]["2"]["texts"] == ["A detailed caption of: un phare (0 ref.)"]


def test_option_mcp():
    from fresque import mcp_server

    tool = next(t for t in mcp_server.TOOLS if t["name"] == "generate_image")
    assert tool["inputSchema"]["properties"]["enhance_prompt"]["type"] == "boolean"


def test_pup_gguf_d_un_type_non_pris_en_charge(tmp_path, tiny, monkeypatch):
    import shutil

    _, text, vision = tiny
    root = tmp_path / "models" / "prompt_upsamplers"
    root.mkdir(parents=True)
    shutil.copy(text, root / text.name)
    shutil.copy(vision, root / vision.name)
    real = gguf.unsupported
    monkeypatch.setattr(gguf, "unsupported",
                        lambda p: ["IQ4_XS"] if p.name == text.name else real(p))
    found = cat.scan([tmp_path / "models"])
    assert not found.upsamplers
    reasons = dict((p.name, r) for p, r in found.ignored)
    assert "IQ4_XS" in reasons[text.name]
    assert "sans modèle de texte" in reasons[vision.name]


def test_vram_rendue_avant_le_chargement_du_pup():
    """Le pup se charge sur le GPU : FLUX doit avoir rendu sa VRAM avant."""
    seen = []
    with TestClient(create_app(Coordinator())) as client:
        holder = {}

        def factory():
            seen.append(holder["w"].engine.released)
            return FakeUpsampler()

        holder["w"] = w = make_worker(client, factory)
        client.post("/v1/jobs", json={"prompt": "x", "enhance_prompt": True})
        assert w.run_once()
    assert seen == [1]

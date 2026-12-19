"""« Prompt upsampler » de FLUX 3 Image Klein (pup de Black Forest Labs), en GGUF.

Le pup réécrit une demande courte (« un chat sur un toit ») en une légende détaillée,
celle que FLUX 3 a vue à l'entraînement. C'est un Qwen3.5 9B (hybride : 3 couches à
« gated delta net » pour 1 couche d'attention) avec une tour de vision Qwen3-VL qui
regarde les images de référence d'une édition.

Fresque le lit depuis deux fichiers de llama.cpp, sans le modèle BF16 officiel :

  - texte : GGUF d'architecture `qwen35` (ex. FLUX-3-Image-Klein-pup-…-Q8_0.gguf) ;
  - vision : « mmproj » GGUF (`clip`, projecteur `qwen3vl_merger`), facultatif (sans
    lui, seul le mode texte → image est possible).

La conversion inverse celle de llama.cpp (conversion/qwen.py, Qwen3NextModel et
_LinearAttentionVReorderBase ; conversion/qwen3vl.py pour la vision) :

  - normes RMS centrées sur zéro (Qwen3.5 calcule `(1 + w) · x`) : llama.cpp ajoute 1,
    sauf à la norme de sortie du delta net (`linear_attn.norm`) ;
  - `ssm_a` = −exp(A_log) ; `ssm_dt.bias` = dt_bias ; `ssm_conv1d` sans son axe 1 ;
  - têtes V du delta net (32 pour 16 têtes K) passées de l'ordre groupé par tête K à
    l'ordre « en tuiles » (V, Z, alpha, beta, A, dt, canaux V du conv1d, colonnes de
    `ssm_out`) ;
  - vision : le Conv3d du patch coupé en deux Conv2d sur l'axe temporel (`v.patch_embd
    .weight` et `.weight.1`), merger en `mm.0` / `mm.2` / `v.post_ln`.

Utilisation (src/flux3/pup.py de BFL, réglages repris) : invite système de
`system_prompts.json` (fichier de BFL, Apache 2.0, livré avec Fresque) selon le mode,
« t2i » sans référence, « i2i » avec ; décodage glouton, `enable_thinking=False`,
3584 jetons au plus, pénalité de présence 1,5 en t2i ; références ramenées à 1 Mpx
(une seule), 724² (deux) ou 512² (plus), multiples de 32, recompressées en JPEG 92.

Ce module ne charge PyTorch qu'à l'utilisation (détection par le catalogue sans GPU).
"""

from __future__ import annotations

import io
import json
import math
import re
import time
from functools import cache
from pathlib import Path

from fresque import gguf

TEXT_ARCH = "qwen35"
VISION_PROJECTOR = "qwen3vl_merger"
SYSTEM_PROMPTS = Path(__file__).with_name("pup_system_prompts.json")
MODES = ("t2i", "i2i", "t2i_bbox", "i2i_bbox")
MAX_NEW_TOKENS = 3584
PRESENCE_PENALTY = {"t2i": 1.5, "i2i": 0.0}
I2I_SCAFFOLD = ("Reference images follow in order (the first image, the second image, ...).\n"
                "User request: {instruction}\n"
                "Output the caption.")
MAX_REFERENCES = 10
REFERENCE_MULTIPLE = 32
MAX_ASPECT_RATIO = 200
JPEG_QUALITY = 92


def max_reference_pixels(count: int) -> int:
    """Pixels au plus de chaque référence : 1 Mpx pour une, moins pour plusieurs."""
    return {1: 1024 * 1024, 2: 724 * 724}.get(count, 512 * 512)


# Découpage en mots de Qwen3.5 (llama.cpp, LLAMA_VOCAB_PRE_TYPE_QWEN35) : celui de Qwen2,
# les marques combinantes (\p{M}) comptées avec les lettres.
QWEN35_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
                r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

# --- Détection ----------------------------------------------------------------------------


def is_text_model(path: Path) -> bool:
    return Path(path).suffix.lower() == ".gguf" and gguf.architecture(path) == TEXT_ARCH


def is_vision_model(path: Path) -> bool:
    """mmproj Qwen3-VL (vision du pup) ?"""
    if Path(path).suffix.lower() != ".gguf":
        return False
    meta, _ = gguf.read(path)
    return (meta.get("general.architecture") == "clip"
            and meta.get("clip.projector_type") == VISION_PROJECTOR)


def vision_fits(text_path: Path, vision_path: Path) -> bool:
    """La tour de vision sort-elle des vecteurs à la taille du modèle de texte ?"""
    text, _ = gguf.read(text_path)
    vision, _ = gguf.read(vision_path)
    return vision.get("clip.vision.projection_dim") == text.get(f"{TEXT_ARCH}.embedding_length")


@cache
def system_prompts() -> dict[str, str]:
    return json.loads(SYSTEM_PROMPTS.read_text(encoding="utf-8"))


def mode_for(images: list) -> str:
    """Mode choisi automatiquement : édition (i2i) s'il y a des références."""
    return "i2i" if images else "t2i"


def canvas_line(width: int | None, height: int | None) -> str:
    """Première ligne « TARGET CANVAS: W:H » prévue par l'invite t2i (rapport réduit)."""
    if not width or not height:
        return ""
    g = math.gcd(width, height)
    return f"TARGET CANVAS: {width // g}:{height // g}\n"


def messages(prompt: str, images: int, width: int | None = None,
             height: int | None = None) -> list[dict]:
    """Conversation envoyée au pup (format de BFL) : images d'abord pour une édition."""
    mode = "i2i" if images else "t2i"
    system = {"role": "system", "content": system_prompts()[mode]}
    if not images:
        return [system, {"role": "user", "content": canvas_line(width, height) + prompt}]
    content = [{"type": "image"} for _ in range(images)]
    content.append({"type": "text", "text": I2I_SCAFFOLD.format(instruction=prompt)})
    return [system, {"role": "user", "content": content}]


# Description d'une image pour l'entraînement d'un LoRA (invite de Fresque, au style
# des légendes du pup : FLUX 3 a été entraîné sur ce genre de légendes).
CAPTION_SYSTEM = (
    "You write the training captions of a text-to-image model. Look at the image and write "
    "ONE detailed, self-contained caption: the exact text that would make the image model "
    "recreate this picture. Output only the caption, with no greetings, explanations, "
    "Markdown, lists, headings or quotes around it.\n\n"
    "Open with the medium convention (\"Full-color outdoor photograph, ...\", \"Full-color "
    "indoor photograph, ...\", \"Studio photograph, ...\", \"Close-up photograph, ...\", "
    "\"Digital illustration, ...\", \"3D render, ...\", \"Watercolor painting, ...\"). Then "
    "describe the main subject with its exact attributes (shape, materials, colors, "
    "patterns, pose, clothing, expression), then the other objects, the setting and the "
    "background, the lighting, the composition and framing, the camera viewpoint, and the "
    "overall style and color palette. If readable text is actually visible, quote it "
    "verbatim; never invent text, labels or names that are not in the picture.\n\n"
    "Describe only what is visible; never guess names, identities, brands or ages that are "
    "not shown, and add no opinions or quality words (no \"beautiful\", \"masterpiece\"). "
    "Write plain English prose, 80 to 200 words.")
# Variante « sujet » (personnage, objet) : la scène est décrite, mais pas l'apparence du
# sujet principal, nommé « the subject » puis remplacé par le mot déclencheur ; le LoRA
# associe ainsi l'apparence au déclencheur plutôt qu'aux mots de la description. La
# consigne va dans le message de l'utilisateur : dans l'invite système, le pup l'ignore.
CAPTION_SUBJECT_REQUEST = (
    "Write the caption for this image. IMPORTANT: the main subject must be called only "
    "\"the subject\". Do not describe the subject's appearance at all (no colors, shape, "
    "materials, textures, patterns, facial features or other built-in details of the "
    "subject); describe only its pose, placement and what it wears or holds, then the "
    "scene, background, lighting, composition and camera in detail.")
SUBJECT_WORDS = re.compile(r"\b(?:the main subject|the subject)\b", re.IGNORECASE)


# Phrases où le pup commente la consigne au lieu de décrire (« Its exact colors… are not
# described here ») : retirées, d'autant qu'elles citent souvent l'apparence du sujet.
META_SENTENCE = re.compile(
    r"not (?:described|elaborated|detailed)|unelaborated|built-in|identity rather|"
    r"defined by the surrounding|treated as (?:the|its)|defining features|"
    r"exact (?:appearance|colors|form)", re.IGNORECASE)


def name_subject(caption: str, trigger: str) -> str:
    """Mode sujet : phrases de commentaire retirées, « the subject » remplacé par le
    mot déclencheur."""
    sentences = re.split(r"(?<=[.!?])\s+", caption.strip())
    kept = [x for x in sentences if not META_SENTENCE.search(x)]
    caption = " ".join(kept or sentences)
    return SUBJECT_WORDS.sub(trigger, caption) if trigger else caption
CAPTION_REQUEST = "Write the caption for this image."
CAPTION_TRIGGER = (" The main subject is called \"{trigger}\": name it with exactly this word "
                   "where it first appears.")
CAPTION_MAX_TOKENS = 512


def caption_messages(trigger: str = "", subject: bool = False) -> list[dict]:
    text = CAPTION_SUBJECT_REQUEST if subject else CAPTION_REQUEST
    if trigger and not subject:
        text += CAPTION_TRIGGER.format(trigger=trigger)
    return [{"role": "system", "content": CAPTION_SYSTEM},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]


def reference_size(width: int, height: int, count: int) -> tuple[int, int]:
    """Taille d'une référence pour le pup (reference_size de BFL)."""
    if max(width, height) / min(width, height) > MAX_ASPECT_RATIO:
        raise ValueError(f"référence {width}×{height} trop allongée pour l'enrichissement "
                         f"(au plus {MAX_ASPECT_RATIO}:1)")
    m = REFERENCE_MULTIPLE

    def floor(v: float) -> int:
        return max(m, int(math.floor(v / m)) * m)

    cap = max_reference_pixels(count)
    w = max(m, round(width / m) * m)
    h = max(m, round(height / m) * m)
    if w * h > cap:
        beta = math.sqrt(width * height / cap)
        w, h = floor(width / beta), floor(height / beta)
    if w * h > cap:
        if w == m:
            h = floor(cap / w)
        else:
            w = floor(cap / h)
    return w, h


def prepare_reference(image, count: int):
    """RGB sur fond blanc, taille du pup (LANCZOS), passage par un JPEG de qualité 92."""
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
    image = image.convert("RGB")
    size = reference_size(image.width, image.height, count)
    if image.size != size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


# --- Configuration et poids -------------------------------------------------------------


def text_config(meta: dict) -> dict:
    """Configuration Qwen3.5 (partie texte) d'après les métadonnées du GGUF."""
    a = TEXT_ARCH
    layers = int(meta[f"{a}.block_count"])
    recurrent = meta.get(f"{a}.attention.recurrent_layers")
    interval = int(meta.get(f"{a}.full_attention_interval") or 4)
    if recurrent:
        types = ["linear_attention" if r else "full_attention" for r in recurrent[:layers]]
    else:
        types = ["linear_attention" if (i + 1) % interval else "full_attention"
                 for i in range(layers)]
    head_dim = int(meta[f"{a}.attention.key_length"])
    sections = [int(s) for s in meta.get(f"{a}.rope.dimension_sections") or [11, 11, 10]][:3]
    rotary = int(meta.get(f"{a}.rope.dimension_count") or head_dim // 4)
    d_state = int(meta[f"{a}.ssm.state_size"])
    return {
        "vocab_size": None,  # complété d'après token_embd
        "hidden_size": int(meta[f"{a}.embedding_length"]),
        "intermediate_size": int(meta[f"{a}.feed_forward_length"]),
        "num_hidden_layers": layers,
        "num_attention_heads": int(meta[f"{a}.attention.head_count"]),
        "num_key_value_heads": int(meta[f"{a}.attention.head_count_kv"]),
        "head_dim": head_dim,
        "rms_norm_eps": float(meta[f"{a}.attention.layer_norm_rms_epsilon"]),
        "max_position_embeddings": int(meta.get(f"{a}.context_length") or 262144),
        "rope_parameters": {"rope_type": "default",
                            "rope_theta": float(meta[f"{a}.rope.freq_base"]),
                            "partial_rotary_factor": rotary / head_dim,
                            "mrope_section": sections, "mrope_interleaved": True},
        "linear_conv_kernel_dim": int(meta[f"{a}.ssm.conv_kernel"]),
        "linear_key_head_dim": d_state,
        "linear_value_head_dim": d_state,
        "linear_num_key_heads": int(meta[f"{a}.ssm.group_count"]),
        "linear_num_value_heads": int(meta[f"{a}.ssm.time_step_rank"]),
        "layer_types": types,
        "tie_word_embeddings": False,
    }


def vision_config(meta: dict) -> dict:
    c = "clip.vision"
    side = int(meta[f"{c}.image_size"]) // int(meta[f"{c}.patch_size"])
    return {
        "depth": int(meta[f"{c}.block_count"]),
        "hidden_size": int(meta[f"{c}.embedding_length"]),
        "intermediate_size": int(meta[f"{c}.feed_forward_length"]),
        "num_heads": int(meta[f"{c}.attention.head_count"]),
        "patch_size": int(meta[f"{c}.patch_size"]),
        "spatial_merge_size": int(meta.get(f"{c}.spatial_merge_size") or 2),
        "temporal_patch_size": 2,
        "out_hidden_size": int(meta[f"{c}.projection_dim"]),
        "num_position_embeddings": side * side,
        "hidden_act": "gelu_pytorch_tanh",
    }


# Noms llama.cpp → transformers (Qwen3_5ForConditionalGeneration).
TEXT_PREFIX = "model.language_model."
VISION_PREFIX = "model.visual."
_TEXT_GLOBAL = {"token_embd.weight": f"{TEXT_PREFIX}embed_tokens.weight",
                "output_norm.weight": f"{TEXT_PREFIX}norm.weight",
                "output.weight": "lm_head.weight"}
_TEXT_LAYER = {
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight", "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "attn_q.weight": "self_attn.q_proj.weight", "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
    "attn_gate.weight": "linear_attn.in_proj_z.weight",
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "ssm_a": "linear_attn.A_log",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    "ssm_norm.weight": "linear_attn.norm.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight",
}
# Normes RMS centrées sur zéro dans transformers, auxquelles llama.cpp a ajouté 1.
_SHIFTED = ("attn_norm.weight", "post_attention_norm.weight", "attn_q_norm.weight",
            "attn_k_norm.weight", "output_norm.weight")
_VISION_LAYER = {"attn_qkv": "attn.qkv", "attn_out": "attn.proj", "ln1": "norm1",
                 "ln2": "norm2", "ffn_up": "mlp.linear_fc1", "ffn_down": "mlp.linear_fc2"}
_VISION_GLOBAL = {"v.position_embd.weight": "pos_embed.weight",
                  "v.patch_embd.bias": "patch_embed.proj.bias",
                  "v.post_ln.weight": "merger.norm.weight", "v.post_ln.bias": "merger.norm.bias",
                  "mm.0.weight": "merger.linear_fc1.weight", "mm.0.bias": "merger.linear_fc1.bias",
                  "mm.2.weight": "merger.linear_fc2.weight", "mm.2.bias": "merger.linear_fc2.bias"}


def grouped_v_heads(x, dim: int, k_heads: int, v_per_k: int, head_dim: int):
    """Inverse de `_reorder_v_heads` de llama.cpp : têtes V « en tuiles » (v0 de chaque
    groupe, puis v1…) → groupées par tête K (comme transformers)."""
    shape = list(x.shape)
    dim %= len(shape)
    x = x.reshape(*shape[:dim], v_per_k, k_heads, head_dim, *shape[dim + 1:])
    return x.transpose(dim, dim + 1).reshape(shape)


def text_tensor(name: str, value, cfg: dict):
    """(nom transformers, tenseur) pour un tenseur du GGUF de texte, transformations de
    llama.cpp inversées ; None si le tenseur n'est pas connu."""
    import torch

    t = torch.from_numpy(value)
    if name in _TEXT_GLOBAL:
        return _TEXT_GLOBAL[name], (t - 1 if name in _SHIFTED else t)
    parts = name.split(".", 2)
    if len(parts) != 3 or parts[0] != "blk" or parts[2] not in _TEXT_LAYER:
        return None
    layer, part = parts[1], parts[2]
    out = f"{TEXT_PREFIX}layers.{layer}.{_TEXT_LAYER[part]}"
    if part in _SHIFTED:
        return out, t - 1
    k = cfg["linear_num_key_heads"]
    r = cfg["linear_num_value_heads"] // k
    if r > 1 and part.startswith(("attn_qkv", "attn_gate", "ssm_")):
        dk, dv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
        if part == "attn_qkv.weight":
            qk = 2 * k * dk
            t = torch.cat([t[:qk], grouped_v_heads(t[qk:], 0, k, r, dv)])
        elif part == "attn_gate.weight":
            t = grouped_v_heads(t, 0, k, r, dv)
        elif part in ("ssm_alpha.weight", "ssm_beta.weight", "ssm_a", "ssm_dt.bias"):
            t = grouped_v_heads(t, 0, k, r, 1)
        elif part == "ssm_conv1d.weight":
            qk = 2 * k * dk
            t = torch.cat([t[:qk], grouped_v_heads(t[qk:], 0, k, r, dv)])
        elif part == "ssm_out.weight":
            t = grouped_v_heads(t, 1, k, r, dv)
    if part == "ssm_a":
        t = torch.log(-t)  # ssm_a = −exp(A_log)
    elif part == "ssm_conv1d.weight":
        t = t.unsqueeze(1)  # (canaux, noyau) → (canaux, 1, noyau)
    return out, t


def vision_tensors(path: Path):
    """(nom transformers, tenseur) de la tour de vision (mmproj), Conv3d reconstitué."""
    import torch

    patch = {}
    for name, value in gguf.tensor_values(path):
        t = torch.from_numpy(value)
        if name in ("v.patch_embd.weight", "v.patch_embd.weight.1"):
            patch[name] = t
            continue
        if name in _VISION_GLOBAL:
            yield VISION_PREFIX + _VISION_GLOBAL[name], t
            continue
        parts = name.split(".")
        if len(parts) == 5 and parts[:2] == ["v", "blk"] and parts[3] in _VISION_LAYER:
            yield f"{VISION_PREFIX}blocks.{parts[2]}.{_VISION_LAYER[parts[3]]}.{parts[4]}", t
    if len(patch) == 2:  # deux Conv2d (images t et t+1) → Conv3d de noyau temporel 2
        yield (f"{VISION_PREFIX}patch_embed.proj.weight",
               torch.stack([patch["v.patch_embd.weight"], patch["v.patch_embd.weight.1"]], 2))


# --- Tokenizer ------------------------------------------------------------------------------

_TOKEN_KEYS = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type")
CONTROL, USER_DEFINED = 3, 4


def tokenizer_from_gguf(path: Path):
    """Tokenizer BPE (octets) de Qwen3.5 reconstruit depuis le vocabulaire du GGUF."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers
    from tokenizers import pre_tokenizers as pre
    from transformers import PreTrainedTokenizerFast

    meta, _ = gguf.read(path)
    arrays = gguf.string_arrays(path, _TOKEN_KEYS)
    tokens = arrays["tokenizer.ggml.tokens"]
    kinds = arrays.get("tokenizer.ggml.token_type") or [1] * len(tokens)
    merges = [tuple(m.split(" ", 1)) for m in arrays["tokenizer.ggml.merges"]]
    vocab = {t: i for i, t in enumerate(tokens)}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre.Sequence([pre.Split(Regex(QWEN35_SPLIT), behavior="isolated"),
                                      pre.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False)
                            for t, k in zip(tokens, kinds, strict=True) if k == CONTROL])
    tok.add_tokens([AddedToken(t, special=False, normalized=False)
                    for t, k in zip(tokens, kinds, strict=True) if k == USER_DEFINED])
    eos = tokens[int(meta.get("tokenizer.ggml.eos_token_id", vocab.get("<|im_end|>", 0)))]
    pad_id = meta.get("tokenizer.ggml.padding_token_id")
    out = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token=eos,
                                  pad_token=tokens[int(pad_id)] if pad_id is not None else None)
    out.chat_template = meta.get("tokenizer.chat_template")
    return out


# --- Modèle ---------------------------------------------------------------------------------


def build_config(text_path: Path, vision_path: Path | None, tokenizer):
    from transformers import Qwen3_5Config

    meta, tensors = gguf.read(text_path)
    text = text_config(meta)
    text["vocab_size"] = tensors["token_embd.weight"]["shape"][0]
    ids = tokenizer.convert_tokens_to_ids
    eos = [i for i in (ids("<|im_end|>"), ids("<|endoftext|>")) if i is not None]
    text["eos_token_id"], text["pad_token_id"] = eos, ids("<|endoftext|>")
    kwargs = {"text_config": text, "image_token_id": ids("<|image_pad|>"),
              "video_token_id": ids("<|video_pad|>"),
              "vision_start_token_id": ids("<|vision_start|>"),
              "vision_end_token_id": ids("<|vision_end|>")}
    if vision_path is not None:
        kwargs["vision_config"] = vision_config(gguf.read(vision_path)[0])
    config = Qwen3_5Config(**kwargs)
    config.eos_token_id = eos
    return config


def empty_model(config):
    from accelerate import init_empty_weights
    from transformers import Qwen3_5ForConditionalGeneration

    with init_empty_weights(include_buffers=False):
        model = Qwen3_5ForConditionalGeneration(config)
    keep_embeddings_on_cpu(model)
    return model


def keep_embeddings_on_cpu(model) -> None:
    """La table des jetons (248 320 × 4096, ~1,9 Go en BF16) reste en RAM : une recherche
    par jeton y coûte presque rien, et la VRAM gagnée permet au pup de tenir sur une
    carte de 8 Go. `model.to(...)` ne la déplace pas ; ses sorties vont sur l'appareil
    des jetons d'entrée."""
    from torch import nn

    class CpuEmbedding(nn.Embedding):
        def _apply(self, fn, recurse=True):
            return self  # ni déplacée ni convertie par model.to(...)

        def forward(self, input_ids):
            return super().forward(input_ids.to(self.weight.device)).to(input_ids.device)

    model.get_input_embeddings().__class__ = CpuEmbedding


def load_weights(model, text_path: Path, vision_path: Path | None, cfg: dict) -> None:
    """Remplit `model` (vide) avec les poids des GGUF, en BF16, tenseur par tenseur."""
    import torch

    params = dict(model.named_parameters())
    seen = set()

    def put(name: str, value) -> None:
        if name not in params:
            raise ValueError(f"tenseur inattendu pour Qwen3.5 : {name}")
        expected = tuple(params[name].shape)
        if tuple(value.shape) != expected:
            raise ValueError(f"{name} : forme {tuple(value.shape)} au lieu de {expected}")
        module_name, _, attr = name.rpartition(".")
        module = model.get_submodule(module_name)
        setattr(module, attr, torch.nn.Parameter(value.to(torch.bfloat16).contiguous(),
                                                 requires_grad=False))
        seen.add(name)

    for name, value in gguf.tensor_values(text_path):
        converted = text_tensor(name, value, cfg)
        if converted is not None:
            put(*converted)
    if vision_path is not None:
        for name, value in vision_tensors(vision_path):
            put(name, value)
    missing = [n for n in params if n not in seen
               and (vision_path is not None or not n.startswith(VISION_PREFIX))]
    if missing:
        raise ValueError(f"poids absents du GGUF : {missing[:5]} ({len(missing)} au total)")


class PresencePenalty:
    """Pénalité de présence de vLLM : −p sur le logit de chaque jeton déjà produit (les
    jetons du prompt ne comptent pas)."""

    def __init__(self, penalty: float, prompt_length: int):
        self.penalty, self.start = penalty, prompt_length

    def __call__(self, input_ids, scores):
        produced = input_ids[:, self.start:]
        if self.penalty and produced.shape[1]:
            mask = scores.new_zeros(scores.shape, dtype=scores.dtype)
            mask.scatter_(1, produced, self.penalty)
            scores = scores - mask
        return scores


# Couches laissées en BF16 : la tour de vision (petite, sensible).
QUANT_SKIP = ("visual",)


class PromptUpsampler:
    """Le pup chargé une fois ; `__call__` réécrit un prompt. Il quitte le GPU après
    chaque réécriture (`offload`) pour laisser toute la place à FLUX 3."""

    def __init__(self, text_path: Path, vision_path: Path | None = None, *, fmt: str = "nf4",
                 quant_cache_dir: Path | None = None, device: str = "cuda"):
        import torch

        from fresque import quant_cache
        from fresque.quantize import quantize_module

        self.text_path, self.vision_path = Path(text_path), vision_path and Path(vision_path)
        self.fmt, self.device = fmt, device
        t0 = time.perf_counter()
        self.tokenizer = tokenizer_from_gguf(self.text_path)
        self.config = build_config(self.text_path, self.vision_path, self.tokenizer)
        cfg = self.config.text_config.to_dict()
        model = empty_model(self.config)
        if self.vision_path is None:
            model.model.visual = None
        cache_file = None
        if quant_cache_dir is not None and fmt not in ("bf16",):
            st = self.text_path.stat()
            revision = f"{st.st_size}-{int(st.st_mtime)}"
            if self.vision_path is not None:
                vs = self.vision_path.stat()
                revision += f"-v{vs.st_size}-{int(vs.st_mtime)}"
            cache_file = quant_cache.cache_path(Path(quant_cache_dir), self.text_path.stem,
                                                revision, "upsampler", fmt)
        self.from_cache = cache_file is not None and cache_file.is_file()
        if self.from_cache:
            quant_cache.load_into(model, cache_file, fmt, skip=QUANT_SKIP)
            model.to(device)
        else:
            load_weights(model, self.text_path, self.vision_path, cfg)
            quantize_module(model, fmt, device, skip=QUANT_SKIP)
            if cache_file is not None:
                quant_cache.save(model, cache_file)
        model.eval()
        model.generation_config.pad_token_id = self.config.text_config.pad_token_id
        self.model = model
        self.load_s = time.perf_counter() - t0
        self.vram_mib = torch.cuda.memory_allocated() // 2**20 if device == "cuda" else 0
        self.on_device = True

    @property
    def vision(self) -> bool:
        return self.vision_path is not None

    def to_device(self) -> None:
        if not self.on_device:
            self.model.to(self.device)
            self.on_device = True

    def offload(self) -> None:
        """Renvoie le pup en RAM et rend la VRAM au pilote."""
        import torch

        if self.on_device:
            self.model.to("cpu")
            self.on_device = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _image_inputs(self, images):
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
            Qwen2VLImageProcessorPil,
        )

        v = self.config.vision_config
        processor = Qwen2VLImageProcessorPil(
            patch_size=v.patch_size, merge_size=v.spatial_merge_size,
            temporal_patch_size=v.temporal_patch_size, image_mean=[0.5] * 3,
            image_std=[0.5] * 3, size={"shortest_edge": 65536, "longest_edge": 16777216})
        return processor(images=images, return_tensors="pt")

    def inputs(self, prompt: str, images: list | None = None, width: int | None = None,
               height: int | None = None, conversation: list[dict] | None = None) -> dict:
        """Entrées du modèle (jetons, images) pour un prompt, sans le GPU.
        `conversation` : remplace la conversation de BFL (description d'une image)."""
        import torch

        images = list(images or [])
        if len(images) > MAX_REFERENCES:
            raise ValueError(f"l'enrichissement prend au plus {MAX_REFERENCES} références")
        if images and not self.vision:
            raise ValueError("enrichissement d'une édition : la vision du pup (mmproj-…gguf) "
                             "manque à côté du modèle")
        text = self.tokenizer.apply_chat_template(
            conversation or messages(prompt, len(images), width, height), tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        extra = {}
        if images:
            refs = [prepare_reference(im, len(images)) for im in images]
            vision = self._image_inputs(refs)
            merge = self.config.vision_config.spatial_merge_size ** 2
            pad = "<|image_pad|>"
            pieces = text.split(pad)
            if len(pieces) != len(refs) + 1:
                raise RuntimeError("gabarit : nombre d'images incohérent")
            counts = [int(g.prod()) // merge for g in vision["image_grid_thw"]]
            text = pieces[0] + "".join(pad * n + rest
                                       for n, rest in zip(counts, pieces[1:], strict=True))
            extra = {"pixel_values": vision["pixel_values"],
                     "image_grid_thw": vision["image_grid_thw"]}
        ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        out = {"input_ids": ids["input_ids"], "attention_mask": ids["attention_mask"], **extra}
        if images:
            out["mm_token_type_ids"] = (ids["input_ids"] == self.config.image_token_id).to(
                torch.int32)
        return out

    def describe(self, image, trigger: str = "", subject: bool = False,
                 max_new_tokens: int = CAPTION_MAX_TOKENS) -> str:
        """Légende détaillée d'une image (en anglais), pour entraîner un LoRA ; le mot
        déclencheur `trigger`, s'il est donné, y nomme le sujet principal. `subject` :
        apparence du sujet principal tue, désigné par « the subject »."""
        if not self.vision:
            raise ValueError("description d'image : la vision du pup (mmproj-…gguf) manque "
                             "à côté du modèle")
        return self.__call__("", [image], max_new_tokens=max_new_tokens,
                             conversation=caption_messages(trigger, subject))

    def __call__(self, prompt: str, images: list | None = None, *, width: int | None = None,
                 height: int | None = None, max_new_tokens: int = MAX_NEW_TOKENS,
                 conversation: list[dict] | None = None) -> str:
        """Prompt réécrit (légende détaillée, en anglais) ; mode choisi selon `images`."""
        import torch
        from transformers import LogitsProcessorList

        mode = mode_for(images)
        inputs = self.inputs(prompt, images, width, height, conversation)
        self.to_device()
        dev = {k: v.to(self.device) for k, v in inputs.items()}
        if "pixel_values" in dev:
            dev["pixel_values"] = dev["pixel_values"].to(torch.bfloat16)
        length = dev["input_ids"].shape[1]
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                **dev, max_new_tokens=max_new_tokens, do_sample=False,
                logits_processor=LogitsProcessorList(
                    [PresencePenalty(PRESENCE_PENALTY[mode], length)]),
                eos_token_id=self.config.eos_token_id,
                pad_token_id=self.config.text_config.pad_token_id)
        new = out[0, length:]
        self.last_stats = {"prompt_tokens": length, "new_tokens": int(new.shape[0]),
                           "generate_s": time.perf_counter() - t0}
        caption = self.tokenizer.decode(new, skip_special_tokens=True).strip()
        if not caption:
            raise RuntimeError("enrichissement du prompt : réponse vide")
        return caption

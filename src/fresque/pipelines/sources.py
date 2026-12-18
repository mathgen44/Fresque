"""Sources de modèles pour FLUX.2 Klein : d'où viennent les composants.

  DiffusersSource : un dépôt au format diffusers (Hugging Face, `models/diffusers/`).
  FilesSource     : des fichiers séparés à la manière de ComfyUI (catalogue), y compris
                    au format d'origine de BFL, en FP8 « mixte » et en INT8 de ComfyUI.

Une source fournit chaque composant en BF16 sur le CPU (l'encodeur déjà tronqué),
ou vide (paramètres sur `meta`) pour le remplir depuis le cache des poids quantifiés.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path

from fresque import catalog as cat
from fresque import metrics

# Fichiers communs à toute la famille FLUX.2 Klein (tokenizer Qwen3, scheduler, VAE),
# pris dans un dépôt diffusers local ou téléchargés (~180 Mo) si aucun n'est présent.
BASE_REPO = "black-forest-labs/FLUX.2-klein-4B"
BASE_PATTERNS = ["model_index.json", "scheduler/*", "tokenizer/*", "vae/*",
                 "text_encoder/config.json", "text_encoder/generation_config.json",
                 "transformer/config.json"]


def base_assets(models_dir: Path) -> Path:
    for directory in cat._diffusers_repos(Path(models_dir)).values():
        if (directory / "tokenizer").is_dir() and (directory / "vae").is_dir():
            return directory
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(BASE_REPO, allow_patterns=BASE_PATTERNS,
                                  cache_dir=Path(models_dir) / "huggingface"))


def _common_parts(directory: Path):
    from diffusers import FlowMatchEulerDiscreteScheduler
    from transformers import AutoTokenizer

    return (FlowMatchEulerDiscreteScheduler.from_pretrained(directory, subfolder="scheduler"),
            AutoTokenizer.from_pretrained(directory / "tokenizer"))


class DiffusersSource:
    family = "flux2"  # dépôts diffusers : FLUX.2 Klein seulement

    def __init__(self, directory: Path, name: str | None = None):
        self.directory = Path(directory)
        self.name = name or self.directory.parent.parent.name
        index = json.loads((self.directory / "model_index.json").read_text(encoding="utf-8"))
        self.distilled = bool(index.get("is_distilled", True))

    @property
    def text_encoder_name(self) -> str:
        return f"{self.name} (intégré)"

    def with_text_encoder(self, name: str | None):
        """Encodeur intégré au dépôt : seul le choix automatique est possible."""
        if not name or name == cat.AUTO_TEXT_ENCODER:
            return self
        raise cat.TextEncoderError(
            f"{self.name} : dépôt diffusers, son encodeur de texte est intégré "
            f"(« {name} » ne peut pas le remplacer)")

    def ids(self, component: str) -> tuple[str, str]:
        """(modèle, révision) : clés des caches (embeddings, poids quantifiés)."""
        return self.directory.parent.parent.name, self.directory.name

    def sizes_mib(self) -> dict[str, int]:
        from fresque.pipelines.flux2_klein import COMPONENTS, kept_tensor

        sizes = {}
        for name in COMPONENTS:
            total = 0
            for f in (self.directory / name).glob("*.safetensors"):
                for tensor, info in cat.read_header(f).items():
                    if kept_tensor(name, tensor):
                        start, end = info["data_offsets"]
                        total += end - start
            sizes[name] = total // metrics.MIB
        return sizes

    def load(self, component: str):
        import torch

        from fresque.pipelines.flux2_klein import truncate_text_encoder

        if component == "transformer":
            from diffusers import Flux2Transformer2DModel

            return Flux2Transformer2DModel.from_pretrained(
                self.directory, subfolder="transformer", torch_dtype=torch.bfloat16)
        if component == "text_encoder":
            from transformers import Qwen3ForCausalLM

            model = Qwen3ForCausalLM.from_pretrained(self.directory / "text_encoder",
                                                     dtype=torch.bfloat16)
            truncate_text_encoder(model)
            return model
        from diffusers import AutoencoderKLFlux2

        return AutoencoderKLFlux2.from_pretrained(self.directory, subfolder="vae",
                                                  torch_dtype=torch.bfloat16)

    def empty(self, component: str):
        from accelerate import init_empty_weights

        from fresque.pipelines.flux2_klein import truncate_text_encoder

        with init_empty_weights(include_buffers=False):
            if component == "transformer":
                from diffusers import Flux2Transformer2DModel

                cfg = Flux2Transformer2DModel.load_config(self.directory / "transformer")
                return Flux2Transformer2DModel.from_config(cfg)
            if component == "text_encoder":
                from transformers import AutoConfig, Qwen3ForCausalLM

                model = Qwen3ForCausalLM(AutoConfig.from_pretrained(
                    self.directory / "text_encoder"))
                truncate_text_encoder(model)
                return model
        raise ValueError(f"composant non pris en charge par le cache : {component}")

    def parts(self):
        return _common_parts(self.directory)


# --- Fichiers séparés (ComfyUI) ----------------------------------------------------------

# À incrémenter quand la lecture des fichiers change : invalide les caches (poids
# quantifiés, embeddings) calculés avec l'ancienne conversion.
CONVERSION_VERSION = 2


# Valeurs du format E2M1 (FP4) : bit de signe + 3 bits.
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _from_blocked(blocked, rows: int, cols: int):
    """Remet à plat des facteurs d'échelle rangés dans l'ordre de cuBLAS (tuiles
    128 × 4), comme `comfy_kitchen.float_utils.from_blocked`."""
    row_blocks, col_blocks = -(-rows // 128), -(-cols // 4)
    step = blocked.reshape(-1, 32, 16).reshape(-1, 32, 4, 4).transpose(1, 2)
    step = step.reshape(row_blocks, col_blocks, 4, 32, 4).reshape(row_blocks, col_blocks, 128, 4)
    return step.permute(0, 2, 1, 3).reshape(row_blocks * 128, col_blocks * 4)[:rows, :cols]


def dequantize_nvfp4(packed, block_scale, global_scale, *, hi_first=False, swizzled=False):
    """NVFP4 : deux valeurs E2M1 par octet, un facteur FP8 par bloc de 16 valeurs, un
    facteur global FP32. Conventions : torchao = quartet bas en premier, facteurs à plat ;
    ComfyUI = quartet haut en premier, facteurs dans l'ordre de cuBLAS."""
    import torch

    table = torch.tensor(_E2M1, dtype=torch.float32)
    low = table[(packed & 0x0F).long()]
    high = table[(packed >> 4).long()]
    pair = (high, low) if hi_first else (low, high)
    values = torch.stack(pair, dim=-1).reshape(packed.shape[0], -1)
    blocks = values.shape[1] // 16
    if swizzled:
        block_scale = _from_blocked(block_scale, values.shape[0], blocks)
    scales = block_scale.float().reshape(values.shape[0], -1)[:, :blocks]
    return values * scales.repeat_interleave(16, dim=1) * global_scale.float()


def _hadamard(size: int):
    """Matrice de Hadamard « régulière » normalisée de ComfyUI (ConvRot) : produits de
    Kronecker de H4 ; symétrique et orthogonale, donc sa propre inverse."""
    import torch

    if size < 4 or 4 ** round(math.log(size, 4)) != size:
        raise ValueError(f"taille de groupe ConvRot invalide : {size} (puissance de 4 attendue)")
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
                      dtype=torch.float32)
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    return h / size ** 0.5


def dequantize_int8(q, scale, *, convrot_groupsize: int | None = None):
    """INT8 de ComfyUI : valeur × échelle (par ligne ou globale). Avec ConvRot, les poids
    ont été tournés par blocs de colonnes (W @ Hᵀ) avant quantification : on applique la
    rotation inverse (H est sa propre inverse)."""
    w = q.float() * scale.float()
    if convrot_groupsize:
        out_f, in_f = w.shape
        if in_f % convrot_groupsize:
            raise ValueError(f"{in_f} colonnes : non divisible par {convrot_groupsize} (ConvRot)")
        h = _hadamard(convrot_groupsize)
        w = (w.reshape(out_f, -1, convrot_groupsize) @ h.T).reshape(out_f, in_f)
    return w


def _comfy_quant(f, keys: set, stem: str) -> dict:
    """Description de quantification d'une couche ComfyUI (`<couche>.comfy_quant`)."""
    key = f"{stem}.comfy_quant"
    if key not in keys:
        return {}
    try:
        return json.loads(bytes(f.get_tensor(key).tolist()))
    except ValueError:
        return {}


def read_state_dict(path: Path, keep=lambda k: True, rename=lambda k: k) -> dict:
    """Lit un fichier safetensors en BF16. Le FP8, le NVFP4 et l'INT8 (dont « convrot »)
    de ComfyUI sont décompressés ; leurs métadonnées de quantification sont ignorées."""
    import torch
    from safetensors import safe_open

    if Path(path).suffix.lower() == ".gguf":  # encodeur de texte de llama.cpp
        from fresque import gguf

        return gguf.read_state_dict(Path(path), keep=keep, rename=rename)
    out = {}
    with safe_open(str(path), framework="pt") as f:
        keys = set(f.keys())
        for key in sorted(keys):
            if cat._is_quant_meta(key) or not keep(key):
                continue
            tensor = f.get_tensor(key)
            stem = key.removesuffix(".weight")
            if tensor.dtype == torch.int8:
                quant = _comfy_quant(f, keys, stem)
                fmt = quant.get("format", "int8_tensorwise")
                if f"{stem}.weight_scale" not in keys or fmt not in ("int8_tensorwise",
                                                                     "int8_rowwise"):
                    raise ValueError(f"{path.name} : {key} en INT8 de format non pris en charge "
                                     f"({quant.get('format', 'sans échelle')})")
                tensor = dequantize_int8(
                    tensor, f.get_tensor(f"{stem}.weight_scale"),
                    convrot_groupsize=int(quant.get("convrot_groupsize", 256))
                    if quant.get("convrot") else None)
            elif tensor.dtype == torch.uint8 and f"{stem}.weight_scale_2" in keys:
                tensor = dequantize_nvfp4(tensor, f.get_tensor(f"{stem}.weight_scale"),
                                          f.get_tensor(f"{stem}.weight_scale_2"),
                                          hi_first=True, swizzled=True)  # format ComfyUI
            elif tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                scale_key = next((s for s in (f"{stem}.weight_scale", f"{stem}.scale_weight")
                                  if s in keys), None)
                tensor = tensor.float()
                if scale_key:
                    scale = f.get_tensor(scale_key).float()
                    if scale.dim() == 1 and scale.numel() == tensor.shape[0] > 1:
                        scale = scale.view(-1, *([1] * (tensor.dim() - 1)))
                    tensor = tensor * scale
            if tensor.is_floating_point():
                tensor = tensor.to(torch.bfloat16)
            out[rename(key)] = tensor
    return out


def flux3_transformer_config(cfg: dict) -> dict:
    hidden = cfg["hidden"]
    return {
        "in_channels": cfg["in_channels"], "cond_in_channels": cfg["cond_in_channels"],
        "num_layers": cfg["num_layers"], "num_single_layers": cfg["num_single_layers"],
        "attention_head_dim": 128, "num_attention_heads": hidden // 128,
        "joint_attention_dim": cfg["joint_attention_dim"], "mlp_ratio": cfg["mlp_ratio"],
        "flow_map": cfg["flow_map"],
    }


def split_fused_qkv(state: dict) -> dict:
    """QKV fusionnés (fichiers ComfyUI de FLUX 3) → q_proj, k_proj, v_proj (format BFL)."""
    import torch

    for key in [k for k in state if k.endswith(".qkv.weight")]:
        stem = key.removesuffix("qkv.weight")
        for name, part in zip(("q_proj", "k_proj", "v_proj"),
                              torch.chunk(state.pop(key), 3, dim=0), strict=True):
            state[f"{stem}{name}.weight"] = part.contiguous()
    return state


def flux2_transformer_config(cfg: dict) -> dict:
    hidden = cfg["hidden"]
    return {
        "attention_head_dim": 128, "axes_dims_rope": [32, 32, 32, 32], "eps": 1e-6,
        "guidance_embeds": cfg["guidance_embeds"], "in_channels": cfg["in_channels"],
        "joint_attention_dim": cfg["joint_attention_dim"], "mlp_ratio": cfg["mlp_ratio"],
        "num_attention_heads": hidden // 128, "num_layers": cfg["num_layers"],
        "num_single_layers": cfg["num_single_layers"], "out_channels": None,
        "patch_size": 1, "rope_theta": 2000, "timestep_guidance_channels": 256,
    }


class FilesSource:
    def __init__(self, entry: cat.ModelEntry, base_dir: Path, roots: list[Path] | None = None):
        """`roots` : dossiers de modèles, relus si un encodeur demandé n'était pas encore
        présent au chargement du modèle."""
        from fresque.pipelines import flux2_klein, flux3_klein

        self.entry = entry
        self.roots = list(roots or [])
        self.name = entry.name
        self.base = Path(base_dir)
        self.distilled = entry.distilled
        self.family = entry.family
        # Couches de l'encodeur gardées : jusqu'à la dernière dont l'état caché sert.
        self.keep_layers = (flux3_klein.TEXT_ENCODER_KEEP_LAYERS if self.family == "flux3"
                            else flux2_klein.TEXT_ENCODER_KEEP_LAYERS)

    @property
    def text_encoder_name(self) -> str:
        return self.entry.text_encoder.name

    def with_text_encoder(self, name: str | None) -> FilesSource:
        """Même modèle avec l'encodeur `name` (None ou « automatique » : celui que le
        catalogue préfère). Lève cat.TextEncoderError s'il est absent ou incompatible."""
        entry = self.entry
        if name and name != cat.AUTO_TEXT_ENCODER and name not in entry.text_encoder_names() \
                and self.roots:  # déposé depuis le chargement du modèle ?
            fresh = cat.scan(self.roots).find(self.name)
            if fresh is not None and fresh.transformer is not None \
                    and fresh.transformer.path == entry.transformer.path:
                entry = fresh
        if not name or name == cat.AUTO_TEXT_ENCODER:
            entry = replace(entry, text_encoder=entry.text_encoders[0]) \
                if entry.text_encoders else entry
        else:
            entry = entry.with_text_encoder(name)
        source = copy.copy(self)
        source.entry = entry
        return source

    def _te_key(self, key: str) -> str:
        """Nom d'un tenseur de l'encodeur dans Qwen3ForCausalLM (`model.layers.…`)."""
        prefix = self.entry.text_encoder.config["prefix"]
        if not prefix:
            return f"model.{key}"
        if prefix != "model." and key.startswith(prefix):
            return "model." + key[len(prefix):]
        return key

    def _file(self, component: str) -> cat.ModelFile | None:
        return {"transformer": self.entry.transformer, "text_encoder": self.entry.text_encoder,
                "vae": self.entry.vae}[component]

    def ids(self, component: str) -> tuple[str, str]:
        f = self._file(component)
        if f is None:  # VAE commun : celui du dépôt de base
            return self.base.parent.parent.name, self.base.name
        return f.name, f"{f.revision}-c{CONVERSION_VERSION}"

    def sizes_mib(self) -> dict[str, int]:
        from fresque.pipelines.flux2_klein import kept_tensor

        te = self.entry.text_encoder
        te_bytes = sum(
            cat._numel(info["shape"]) * 2
            for key, info in cat.read_header(te.path).items()
            if not cat._is_quant_meta(key) and not key.startswith(("model.visual.", "visual."))
            and kept_tensor("text_encoder", self._te_key(key), self.keep_layers)
        )
        vae = self.entry.vae.bf16_mib if self.entry.vae else sum(
            f.stat().st_size for f in (self.base / "vae").glob("*.safetensors")) // metrics.MIB
        return {"text_encoder": te_bytes // metrics.MIB,
                "transformer": self.entry.transformer.bf16_mib, "vae": vae}

    def _qwen_config(self):
        from transformers import AutoConfig

        from fresque.pipelines import flux3_klein

        c = self.entry.text_encoder.config
        cfg = AutoConfig.from_pretrained(self.base / "text_encoder")
        n = c["num_hidden_layers"]
        for key in ("hidden_size", "intermediate_size", "num_attention_heads",
                    "num_key_value_heads", "head_dim", "vocab_size"):
            setattr(cfg, key, c[key])
        cfg.num_hidden_layers = n
        cfg.layer_types = ["full_attention"] * n
        cfg.max_window_layers = n
        cfg.tie_word_embeddings = False
        if self.family == "flux3":
            # Partie texte de Qwen3-VL : même architecture que Qwen3, avec une autre base
            # des positions (RoPE). Pour du texte seul, les trois axes de son RoPE
            # multimodal ont la même position : c'est le RoPE ordinaire.
            cfg.rope_parameters = {"rope_type": "default",
                                   "rope_theta": flux3_klein.QWEN3_VL_ROPE_THETA}
        if n < self.keep_layers:
            raise ValueError(f"encodeur trop court ({n} couches, "
                             f"{self.keep_layers} nécessaires)")
        return cfg

    def empty(self, component: str):
        import torch
        from accelerate import init_empty_weights

        from fresque.pipelines.flux2_klein import truncate_text_encoder

        with init_empty_weights(include_buffers=False):
            if component == "transformer" and self.family == "flux3":
                from diffusers import Flux3Transformer2DModel

                return Flux3Transformer2DModel.from_config(
                    flux3_transformer_config(self.entry.transformer.config))
            if component == "transformer":
                from diffusers import Flux2Transformer2DModel

                return Flux2Transformer2DModel.from_config(
                    flux2_transformer_config(self.entry.transformer.config))
            if component == "text_encoder":
                from transformers import Qwen3ForCausalLM

                model = Qwen3ForCausalLM(self._qwen_config())
                truncate_text_encoder(model, self.keep_layers)
                # Pas de tête de langage : seuls les états cachés servent à l'encodage.
                model.lm_head = torch.nn.Identity()
                return model
        raise ValueError(f"composant non pris en charge par le cache : {component}")

    def load(self, component: str):
        import torch

        if component == "transformer":
            tr = self.entry.transformer
            state = read_state_dict(tr.path)
            if self.family == "flux3":
                from diffusers.loaders.single_file_utils import (
                    convert_flux3_transformer_checkpoint_to_diffusers,
                )

                state = convert_flux3_transformer_checkpoint_to_diffusers(
                    split_fused_qkv(state))
            elif tr.layout == "bfl":
                from diffusers.loaders.single_file_utils import (
                    convert_flux2_transformer_checkpoint_to_diffusers,
                )

                state = convert_flux2_transformer_checkpoint_to_diffusers(state)
            model = self.empty("transformer")
            _load(model, state, tr.path)
            return model
        if component == "text_encoder":
            te = self.entry.text_encoder

            def keep(key: str) -> bool:
                full = self._te_key(key)
                if full.startswith("model.layers."):
                    return int(full.split(".")[2]) < self.keep_layers
                # Tour de vision de Qwen3-VL : inutile pour encoder un prompt.
                return not full.startswith(("lm_head.", "model.visual.", "visual."))

            state = read_state_dict(te.path, keep=keep, rename=self._te_key)
            model = self.empty("text_encoder")
            _load(model, state, te.path)
            return model
        from diffusers import AutoencoderKLFlux2

        if self.entry.vae is None:
            return AutoencoderKLFlux2.from_pretrained(self.base, subfolder="vae",
                                                      torch_dtype=torch.bfloat16)
        vae = AutoencoderKLFlux2.from_config(AutoencoderKLFlux2.load_config(self.base / "vae"))
        vae.load_state_dict(read_state_dict(self.entry.vae.path))
        return vae.to(torch.bfloat16)

    def parts(self):
        return _common_parts(self.base)


def _load(model, state: dict, path: Path) -> None:
    result = model.load_state_dict(state, assign=True, strict=False)
    missing = [k for k, p in model.named_parameters() if p.is_meta]
    if missing or result.unexpected_keys:
        raise ValueError(
            f"{path.name} : poids incompatibles (manquants : {missing[:4]}, "
            f"en trop : {result.unexpected_keys[:4]})")


def resolve(model: str, roots: list[Path], models_dir: Path, text_encoder: str | None = None):
    """Source pour un nom du catalogue ou un identifiant Hugging Face, avec l'encodeur
    de texte `text_encoder` (None : choix automatique du catalogue)."""
    from fresque.pipelines.flux2_klein import ensure_downloaded

    catalog = cat.scan(roots)
    entry = catalog.find(model)
    if entry is not None and entry.source == "files":
        source = FilesSource(entry, base_assets(models_dir), roots)
    elif entry is not None:
        source = DiffusersSource(entry.directory, name=model)
    elif "/" in model:  # identifiant Hugging Face pas encore téléchargé
        source = DiffusersSource(ensure_downloaded(model, Path(models_dir)), name=model)
    else:
        raise ValueError(f"modèle introuvable : {model} (voir `fresque models`)")
    return source.with_text_encoder(text_encoder)

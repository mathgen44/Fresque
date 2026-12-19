"""Catalogue des modèles : dossiers à la manière de ComfyUI.

Il suffit de déposer un fichier `.safetensors` dans l'un des dossiers suivants,
sous `models/` ou sous un dossier supplémentaire (`models.extra_paths`, par exemple
le dossier `models` d'une installation ComfyUI existante) :

  diffusion_models/ (ou unet/)   modèle de débruitage (FLUX.2 Klein, FLUX 3 Image Klein)
  text_encoders/ (ou clip/)      encodeur de texte (Qwen3, Qwen3-VL…)
  vae/                           VAE
  prompt_upsamplers/             « prompt upsampler » de FLUX 3 (pup, GGUF de llama.cpp) et
                                 sa vision (mmproj) ; aussi reconnu dans text_encoders/ et
                                 diffusion_models/

Chaque fichier est reconnu en lisant seulement son en-tête (noms et formes des
tenseurs) : architecture, dimensions, format (original BFL, diffusers, FP8 de
ComfyUI, INT8 « convrot » de ComfyUI). Un modèle de débruitage devient un modèle
utilisable dès qu'un encodeur compatible est présent : pour FLUX.2, un Qwen3 dont 3
couches sont empilées (dimension d'entrée du texte = 3 × taille de l'encodeur) ; pour
FLUX 3, un Qwen3-VL dont 8 couches sont empilées (8 × taille). Sans VAE compatible,
celui de FLUX.2 (commun aux deux familles) est utilisé.

Quand plusieurs encodeurs conviennent (ex. BF16 et FP8 du même Qwen3), le plus fidèle
est choisi automatiquement ; un autre peut être demandé (`ModelEntry.with_text_encoder`,
nœud « Modèle » de l'éditeur).

Les dépôts au format diffusers (téléchargés depuis Hugging Face dans
`models/huggingface/`, ou copiés dans `models/diffusers/<nom>/`) sont aussi listés.

Ce module ne dépend pas de PyTorch (lecture des en-têtes uniquement).
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path

SUBDIRS = {
    "transformer": ("diffusion_models", "unet"),
    "text_encoder": ("text_encoders", "clip"),
    "vae": ("vae",),
}
EXTENSIONS = (".safetensors", ".sft", ".gguf")  # GGUF : encodeurs de texte et pup seulement
# Dossiers du « prompt upsampler » (pup) de FLUX 3 : le sien, puis ceux où on le dépose
# souvent (le GGUF de texte à côté des modèles, sa vision à côté des encodeurs).
UPSAMPLER_DIRS = ("prompt_upsamplers", "text_encoders", "clip", "diffusion_models", "unet")
# Suffixes des métadonnées de quantification de ComfyUI : ignorés au chargement.
QUANT_SUFFIXES = (".weight_scale", ".weight_scale_2", ".input_scale", ".comfy_quant",
                  ".scale_weight", ".scale_input", ".comfy_attention.config")
BYTES_PER_PARAM = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "F8_E5M2": 1, "U8": 1,
                   "I8": 1, "I64": 8, "I32": 4}


def read_header(path: Path) -> dict:
    if Path(path).suffix.lower() == ".gguf":  # llama.cpp : noms traduits (voir gguf.py)
        from fresque import gguf

        return gguf.header(path)
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    return header


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _is_quant_meta(key: str) -> bool:
    return key.endswith(QUANT_SUFFIXES) or key == "scaled_fp8"


@dataclass
class ModelFile:
    path: Path
    kind: str  # transformer | text_encoder | vae
    family: str  # flux2 | flux3 | qwen3 | flux2_vae
    layout: str  # bfl | diffusers | hf | ldm
    config: dict  # dimensions déduites des tenseurs
    bf16_mib: int  # taille une fois décompressé en BF16
    fp8: bool  # poids quantifiés (FP8, NVFP4, INT8 de ComfyUI) à décompresser au chargement

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def revision(self) -> str:
        """Change si le fichier change : sert aux clés des caches."""
        st = self.path.stat()
        return f"{st.st_size}-{int(st.st_mtime)}"


@dataclass
class ModelEntry:
    """Modèle utilisable : soit un dépôt diffusers, soit des fichiers séparés."""

    name: str
    source: str  # diffusers | files
    directory: Path | None = None  # dépôt diffusers
    transformer: ModelFile | None = None
    text_encoder: ModelFile | None = None
    vae: ModelFile | None = None  # None : VAE de FLUX.2 par défaut
    distilled: bool = True
    # Encodeurs compatibles, du préféré (choix automatique) au moins fidèle.
    text_encoders: list[ModelFile] = field(default_factory=list)

    @property
    def family(self) -> str:
        """flux2 ou flux3 (un dépôt diffusers est toujours FLUX.2 Klein)."""
        return self.transformer.family if self.transformer else "flux2"

    def describe(self) -> str:
        if self.source == "diffusers":
            return f"{self.name} (dépôt diffusers)"
        vae = self.vae.name if self.vae else "VAE FLUX.2 par défaut"
        others = [te.name for te in self.text_encoders if te.name != self.text_encoder.name]
        also = f" (au choix aussi : {', '.join(others)})" if others else ""
        return f"{self.name} — encodeur {self.text_encoder.name}{also}, {vae}"

    def text_encoder_names(self) -> list[str]:
        """Encodeurs au choix pour ce modèle ; le premier est le choix automatique."""
        return [te.name for te in self.text_encoders]

    def with_text_encoder(self, name: str | None) -> ModelEntry:
        """Ce modèle avec l'encodeur `name` (None : choix automatique).
        Lève TextEncoderError si l'encodeur est absent ou incompatible."""
        if not name or name == AUTO_TEXT_ENCODER:
            return self
        if self.source == "diffusers":
            raise TextEncoderError(
                f"{self.name} : dépôt diffusers, son encodeur de texte est intégré "
                f"(« {name} » ne peut pas le remplacer)")
        te = next((f for f in self.text_encoders if f.name == name), None)
        if te is None:
            choices = ", ".join(self.text_encoder_names()) or "aucun"
            raise TextEncoderError(
                f"encodeur de texte « {name} » incompatible avec {self.name} ou absent "
                f"({text_encoder_wanted(self.transformer)} attendu ; au choix : {choices})")
        return replace(self, text_encoder=te)


@dataclass
class Upsampler:
    """« Prompt upsampler » de FLUX 3 : GGUF Qwen3.5 (texte) et sa vision facultative."""

    path: Path
    vision: Path | None = None

    @property
    def name(self) -> str:
        return self.path.stem

    def describe(self) -> str:
        if self.vision is None:
            return f"{self.name} — texte → image seulement (vision mmproj absente)"
        return f"{self.name} — vision {self.vision.stem} (texte → image et édition)"


@dataclass
class Catalog:
    entries: dict[str, ModelEntry] = field(default_factory=dict)
    files: list[ModelFile] = field(default_factory=list)
    ignored: list[tuple[Path, str]] = field(default_factory=list)  # fichier, raison
    upsamplers: list[Upsampler] = field(default_factory=list)  # le premier sert par défaut

    @property
    def upsampler(self) -> Upsampler | None:
        return self.upsamplers[0] if self.upsamplers else None

    def names(self) -> list[str]:
        return list(self.entries)

    def find(self, name: str) -> ModelEntry | None:
        return self.entries.get(name)


AUTO_TEXT_ENCODER = "automatique"  # encodeur choisi par le catalogue


class TextEncoderError(ValueError):
    """Encodeur de texte demandé absent ou incompatible avec le modèle."""


# --- Reconnaissance des fichiers ------------------------------------------------------


def _layers(header: dict, prefix: str) -> int:
    pattern = re.compile(rf"^{re.escape(prefix)}\.(\d+)\.")
    return len({m.group(1) for k in header if (m := pattern.match(k))})


# Encodeur de FLUX 3 : 8 couches de Qwen3-VL empilées ; de FLUX.2 : 3 couches de Qwen3.
STACKED_LAYERS = {"flux2": 3, "flux3": 8}


def text_encoder_wanted(tr: ModelFile) -> str:
    """Encodeur attendu par un modèle de débruitage, en clair."""
    stacked = STACKED_LAYERS[tr.family]
    kind = "Qwen3-VL" if tr.family == "flux3" else "Qwen3"
    return f"{kind} de taille {tr.config['joint_attention_dim'] // stacked}"


def compatible_text_encoders(tr: ModelFile, encoders: list[ModelFile]) -> list[ModelFile]:
    """Encodeurs utilisables avec `tr`, du préféré au moins fidèle.

    Dimension : couches empilées × taille de l'encodeur = dimension d'entrée du texte.
    FLUX 3 a été entraîné avec Qwen3-VL ; FLUX.2 avec Qwen3 texte (Qwen3-VL n'y sert
    qu'en dernier recours). Ensuite, encodeur non quantifié (plus fidèle), puis hors GGUF
    (souvent une version modifiée du modèle : seulement si on la choisit), puis par nom."""
    needed = tr.config["joint_attention_dim"]
    stacked = STACKED_LAYERS[tr.family]
    vision = tr.family == "flux3"
    found = [te for te in encoders if stacked * te.config["hidden_size"] == needed
             and (te.config.get("vision") or not vision)]
    return sorted(found, key=lambda f: (f.config.get("vision", False) != vision, f.fp8,
                                        f.path.suffix.lower() == ".gguf", f.name))


def _detect_flux3(h: dict) -> dict | None:
    """FLUX 3 Image Klein, au format d'origine de BFL (ou de ComfyUI, QKV fusionnés)."""
    if "early_stream_modulations.image.lin.weight" not in h or "txt_in.weight" not in h:
        return None
    hidden, in_ch = h["emb_in.image.weight"]["shape"]
    mlp_in = h.get("single_blocks.0.mlp_in.weight", {}).get("shape", [0])[0]
    return {
        "num_layers": _layers(h, "txt_mode_blocks"),
        "num_single_layers": _layers(h, "single_blocks"),
        "hidden": hidden, "in_channels": in_ch,
        "cond_in_channels": h["emb_in.image_cond.weight"]["shape"][1],
        "joint_attention_dim": h["txt_in.weight"]["shape"][1],
        "mlp_ratio": (mlp_in / 2) / hidden if mlp_in else 3.0,
        # Modèle distillé (« flow map ») : il reçoit aussi le pas visé à chaque étape.
        "flow_map": "ref_time_in.in_layer.weight" in h,
    }


def _detect_transformer(h: dict) -> tuple[str, dict] | None:
    if "img_in.weight" in h and "txt_in.weight" in h:  # format original BFL / ComfyUI
        hidden, in_ch = h["img_in.weight"]["shape"]
        mlp_in = h.get("double_blocks.0.img_mlp.0.weight", {}).get("shape", [0])[0]
        return "bfl", {
            "num_layers": _layers(h, "double_blocks"),
            "num_single_layers": _layers(h, "single_blocks"),
            "hidden": hidden, "in_channels": in_ch,
            "joint_attention_dim": h["txt_in.weight"]["shape"][1],
            "mlp_ratio": (mlp_in / 2) / hidden if mlp_in else 3.0,
            "guidance_embeds": any(k.startswith("guidance_in.") for k in h),
        }
    if "x_embedder.weight" in h and "context_embedder.weight" in h:  # format diffusers
        hidden, in_ch = h["x_embedder.weight"]["shape"]
        mlp_in = h.get("transformer_blocks.0.ff.linear_in.weight", {}).get("shape", [0])[0]
        return "diffusers", {
            "num_layers": _layers(h, "transformer_blocks"),
            "num_single_layers": _layers(h, "single_transformer_blocks"),
            "hidden": hidden, "in_channels": in_ch,
            "joint_attention_dim": h["context_embedder.weight"]["shape"][1],
            "mlp_ratio": (mlp_in / 2) / hidden if mlp_in else 3.0,
            "guidance_embeds": any("guidance_embedder" in k for k in h),
        }
    return None


def _detect_qwen3(h: dict) -> dict | None:
    # Qwen3 (`model.layers.`), Qwen3-VL de ComfyUI (`model.language_model.layers.`), ou
    # sans préfixe.
    prefix = next((p for p in ("model.language_model.", "model.")
                   if any(k.startswith(f"{p}layers.") for k in h)), "")
    q = h.get(f"{prefix}layers.0.self_attn.q_proj.weight")
    k = h.get(f"{prefix}layers.0.self_attn.k_proj.weight")
    emb = h.get(f"{prefix}embed_tokens.weight")
    # Qwen3 se distingue de Qwen2 par la normalisation de q et k.
    if not (q and k and emb and f"{prefix}layers.0.self_attn.q_norm.weight" in h):
        return None
    head_dim = h[f"{prefix}layers.0.self_attn.q_norm.weight"]["shape"][0]
    vocab, hidden = emb["shape"]
    return {
        "prefix": prefix,
        # Qwen3-VL (tour de vision en plus) : modèle de langage réentraîné, différent du
        # Qwen3 texte avec lequel Klein a été entraîné ; seulement en dernier recours.
        "vision": any(k.startswith(("model.visual.", "visual.")) for k in h),
        "hidden_size": hidden, "vocab_size": vocab, "head_dim": head_dim,
        "num_hidden_layers": _layers(h, f"{prefix}layers"),
        "num_attention_heads": q["shape"][0] // head_dim,
        "num_key_value_heads": k["shape"][0] // head_dim,
        "intermediate_size": h[f"{prefix}layers.0.mlp.gate_proj.weight"]["shape"][0],
    }


def _detect_vae(h: dict) -> tuple[str, dict] | None:
    if "bn.running_mean" not in h:  # le VAE de FLUX.2 normalise ses latents (bn)
        return None
    latent = h["bn.running_mean"]["shape"][0]
    if any(k.startswith("decoder.up_blocks.") for k in h):
        return "diffusers", {"bn_channels": latent}
    return "ldm", {"bn_channels": latent}


def inspect_file(path: Path, kind: str) -> ModelFile | str:
    """Reconnaît un fichier ; renvoie la raison s'il n'est pas pris en charge."""
    is_gguf = path.suffix.lower() == ".gguf"
    if is_gguf and kind != "text_encoder":
        return "GGUF : pris en charge pour les encodeurs de texte seulement"
    try:
        h = read_header(path)
    except (OSError, ValueError, struct.error) as exc:
        return f"illisible ({exc})"
    tensors = {k: v for k, v in h.items() if not _is_quant_meta(k)}
    # Poids NVFP4 (ComfyUI) : deux valeurs de 4 bits par octet.
    nvfp4 = {k for k in tensors if f"{k.removesuffix('.weight')}.weight_scale_2" in h}
    for k in nvfp4:
        out, packed = tensors[k]["shape"]
        tensors[k] = {**tensors[k], "dtype": "NVFP4", "shape": [out, packed * 2]}
    bf16 = sum(_numel(v["shape"]) * 2 for v in tensors.values()
               if v["dtype"] in ("BF16", "F16", "F32", "F8_E4M3", "F8_E5M2", "NVFP4", "I8")
               or v["dtype"].startswith("GGUF_"))
    # FP8, NVFP4 ou INT8 (ComfyUI, ex. `int8_convrot`), GGUF quantifié (Q4_0, Q8_0, Q4_K…) :
    # décompressés au chargement.
    fp8 = bool(nvfp4) or any(v["dtype"].startswith("F8") or v["dtype"] == "I8"
                             or (v["dtype"].startswith("GGUF_Q")) for v in h.values())
    if kind == "transformer":
        flux3 = _detect_flux3(tensors)
        if flux3 is not None:
            return ModelFile(path, kind, "flux3", "bfl", flux3, bf16 // 2**20, fp8)
        found = _detect_transformer(tensors)
        if found is None:
            return "architecture non reconnue (FLUX.2 ou FLUX 3 attendu)"
        layout, cfg = found
        return ModelFile(path, kind, "flux2", layout, cfg, bf16 // 2**20, fp8)
    if kind == "text_encoder":
        cfg = _detect_qwen3(tensors)
        if cfg is None:
            return "encodeur non pris en charge (Qwen3 attendu ; Mistral de FLUX.2 dev : à venir)"
        if is_gguf:
            from fresque import gguf

            if missing := gguf.unsupported(path):
                return (f"GGUF de type {', '.join(missing)} non pris en charge (Q4_0, Q4_1, "
                        f"Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16 ou F32 attendus)")
            # Qwen3-VL en GGUF : la tour de vision est dans un fichier à part (mmproj).
            cfg["vision"] = gguf.architecture(path) in gguf.VISION_ARCHS
        return ModelFile(path, kind, "qwen3", "hf", cfg, bf16 // 2**20, fp8)
    found = _detect_vae(tensors)
    if found is None:
        return "VAE non reconnu (VAE de FLUX.2 attendu)"
    layout, cfg = found
    if layout != "diffusers":
        return "VAE au format d'origine : conversion à venir (VAE FLUX.2 par défaut utilisé)"
    return ModelFile(path, kind, "flux2_vae", layout, cfg, bf16 // 2**20, fp8)


# --- Parcours des dossiers --------------------------------------------------------------


def _diffusers_repos(root: Path) -> dict[str, Path]:
    """Dépôts diffusers FLUX.2 Klein : cache Hugging Face et `diffusers/<nom>/`."""
    repos = {}
    hub = root / "huggingface"
    for snapshot in sorted(hub.glob("models--*/snapshots/*")):
        index = snapshot / "model_index.json"
        if index.is_file() and _is_klein_repo(index):
            repo = snapshot.parent.parent.name.removeprefix("models--").replace("--", "/", 1)
            repos.setdefault(repo, snapshot)
    for directory in sorted((root / "diffusers").glob("*")):
        index = directory / "model_index.json"
        if index.is_file() and _is_klein_repo(index):
            repos.setdefault(directory.name, directory)
    return repos


def _is_klein_repo(index: Path) -> bool:
    try:
        return json.loads(index.read_text(encoding="utf-8")).get("_class_name") == \
            "Flux2KleinPipeline"
    except (OSError, ValueError):
        return False


def _upsampler_part(path: Path) -> str | None:
    """« text » ou « vision » pour un GGUF du pup, None sinon (ou illisible)."""
    if path.suffix.lower() != ".gguf":
        return None
    from fresque.pipelines import pup

    try:
        if pup.is_text_model(path):
            return "text"
        if pup.is_vision_model(path):
            return "vision"
    except (OSError, ValueError, struct.error):
        return None
    return None


def _scan_upsamplers(roots: list[Path], catalog: Catalog) -> set[Path]:
    """Repère les pup (texte et vision) ; renvoie leurs fichiers, à ne pas inspecter
    comme modèles ou encodeurs."""
    texts, visions, seen = [], [], set()
    for root in roots:
        for sub in UPSAMPLER_DIRS:
            for path in sorted((Path(root) / sub).rglob("*.gguf")):
                if path in seen or not path.is_file():
                    continue
                seen.add(path)
                part = _upsampler_part(path)
                if part == "text":
                    texts.append(path)
                elif part == "vision":
                    visions.append(path)
    if not texts and not visions:
        return set()
    from fresque import gguf
    from fresque.pipelines import pup

    names, refused = set(), set()
    for path in texts + visions:
        if missing := gguf.unsupported(path):
            refused.add(path)
            catalog.ignored.append((path, f"pup GGUF de type {', '.join(missing)} non pris en "
                                          f"charge (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, "
                                          f"Q6_K, F16, BF16 ou F32 attendus)"))
    texts = [t for t in texts if t not in refused]
    visions = [v for v in visions if v not in refused]
    for path in texts:
        if path.stem in names:  # même nom dans deux dossiers : le premier
            continue
        names.add(path.stem)
        fits = [v for v in visions if pup.vision_fits(path, v)]
        # Vision du même dossier d'abord, puis celle dont le nom partage le plus de mots.
        words = set(re.split(r"[-_. ]+", path.stem.lower()))
        fits.sort(key=lambda v: (v.parent != path.parent,
                                 -len(words & set(re.split(r"[-_. ]+", v.stem.lower()))),
                                 v.name))
        catalog.upsamplers.append(Upsampler(path, fits[0] if fits else None))
    used = {u.vision for u in catalog.upsamplers if u.vision}
    for v in visions:
        if v not in used:
            catalog.ignored.append((v, "vision (mmproj) du pup sans modèle de texte compatible"))
    return set(texts) | set(visions) | refused


def scan(roots: list[Path]) -> Catalog:
    catalog = Catalog()
    by_kind: dict[str, list[ModelFile]] = {k: [] for k in SUBDIRS}
    seen: set[tuple[str, str]] = set()
    upsampler_files = _scan_upsamplers(roots, catalog)
    for root in roots:
        root = Path(root)
        for repo, directory in _diffusers_repos(root).items():
            catalog.entries.setdefault(repo, ModelEntry(repo, "diffusers", directory=directory))
        for kind, subdirs in SUBDIRS.items():
            for sub in subdirs:
                for path in sorted((root / sub).rglob("*")):
                    if path.suffix.lower() not in EXTENSIONS or not path.is_file():
                        continue
                    if path in upsampler_files:
                        continue
                    if (kind, path.stem) in seen:  # même nom dans deux dossiers : le premier
                        continue
                    seen.add((kind, path.stem))
                    result = inspect_file(path, kind)
                    if isinstance(result, str):
                        catalog.ignored.append((path, result))
                    else:
                        by_kind[kind].append(result)
                        catalog.files.append(result)

    for tr in by_kind["transformer"]:
        encoders = compatible_text_encoders(tr, by_kind["text_encoder"])
        if not encoders:
            catalog.ignored.append((tr.path, f"aucun encodeur compatible "
                                             f"({text_encoder_wanted(tr)} attendu dans "
                                             f"text_encoders/)"))
            continue
        te = encoders[0]  # choix automatique
        vae = next((v for v in by_kind["vae"]
                    if v.config["bn_channels"] == tr.config["in_channels"]), None)
        name = tr.name
        if name in catalog.entries:
            name = f"{name} ({tr.path.parent.name})"
        catalog.entries[name] = ModelEntry(
            name, "files", transformer=tr, text_encoder=te, vae=vae, text_encoders=encoders,
            # Les variantes « base » de Klein ne sont pas distillées (≈ 50 étapes) ; FLUX 3
            # distillé se reconnaît à ses poids (« flow map »).
            distilled=tr.config["flow_map"] if tr.family == "flux3"
            else "base" not in tr.name.lower(),
        )
    return catalog

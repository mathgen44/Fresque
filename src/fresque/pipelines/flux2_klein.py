"""FLUX.2 [klein] via diffusers, découpé en trois étapes (Phase 1).

  encode  : prompt → embeddings (encodeur de texte Qwen3), mis en cache
  denoise : embeddings → latents (transformer)
  decode  : latents → image (VAE)

La variante 4B est distillée : 4 étapes, guidance 1.0.
"""

from __future__ import annotations

import functools
import gc
import time
from dataclasses import dataclass, field
from pathlib import Path

from fresque import metrics
from fresque.embedding_cache import EmbeddingCache, cache_key
from fresque.residency import Residency

MODEL_4B = "black-forest-labs/FLUX.2-klein-4B"

# Seuls les dossiers des composants diffusers sont téléchargés : le dépôt contient
# aussi un fichier unique `flux-2-klein-4b.safetensors` (7,7 Go) qui fait doublon.
DOWNLOAD_PATTERNS = [
    "model_index.json",
    "scheduler/*",
    "text_encoder/*",
    "tokenizer/*",
    "transformer/*",
    "vae/*",
]
COMPONENTS = ("text_encoder", "transformer", "vae")

# Taille quantifiée / taille BF16, mesurée (RTX 5070 Ti). L'encodeur garde ses
# embeddings en BF16, d'où un ratio plus élevé.
SIZE_FACTORS = {
    "text_encoder": {"bf16": 1.0, "int8wo": 0.55, "fp8dyn": 0.55, "nf4": 0.32},
    "transformer": {"bf16": 1.0, "int8wo": 0.50, "fp8dyn": 0.50, "nf4": 0.26},
}
QUANTIZABLE = ("text_encoder", "transformer")

DEFAULT_STEPS = 4
DEFAULT_GUIDANCE = 1.0
MAX_SEQUENCE_LENGTH = 512

# Mémoire du débruitage, mesurée (RTX 5070 Ti, Klein 4B et 9B) : linéaire en nombre de
# jetons (image produite + références + texte), ~93 octets par jeton et par unité de
# largeur du transformer, et l'allocateur en réserve ~1,5 fois plus. Une référence à
# 1 Mpx ajoute ~4 000 jetons : deux références sur Klein 9B débordent d'une carte de
# 16 Go (débruitage 64 s au lieu de 10 s à 0,5 Mpx).
# Le format du transformer compte : en FP8 dynamique, chaque couche linéaire garde
# aussi l'entrée quantifiée (pic réservé mesuré : 141 à 164 octets par jeton et par
# unité de largeur, 93 × 1,6 = 149) ; en NF4, les poids sont décompressés couche par
# couche et le pic tombe à 71 à 99 (Klein 9B et 4B, 0 à 2 références, 1 à 2,6 Mpx).
# Les formats non mesurés gardent la valeur la plus prudente.
ACTIVATION_BYTES_PER_TOKEN_PER_DIM = 93
ACTIVATION_BYTES_BY_FORMAT = {"nf4": 64}
RESERVE_RATIO = 1.6
REFERENCE_MARGIN_MIB = 512
MAX_REFERENCE_PIXELS = 1024 * 1024  # plafond du pipeline
MIN_REFERENCE_PIXELS = 384 * 384  # en dessous, le détail des références se perd


def bytes_per_token(inner_dim: int, transformer_format: str | None = None) -> float:
    """VRAM réservée par jeton de la séquence pendant le débruitage (voir plus haut)."""
    per_dim = ACTIVATION_BYTES_BY_FORMAT.get(transformer_format,
                                             ACTIVATION_BYTES_PER_TOKEN_PER_DIM)
    return per_dim * inner_dim * RESERVE_RATIO


def fit_references(sizes: list[tuple[int, int]], *, available_bytes: float, width: int,
                   height: int, inner_dim: int,
                   transformer_format: str | None = None) -> list[tuple[int, int]]:
    """Tailles des références pour que le débruitage tienne dans `available_bytes`.

    Chaque référence garde ses proportions ; toutes sont réduites du même facteur,
    sans descendre sous MIN_REFERENCE_PIXELS (au-delà, mieux vaut un débruitage lent
    que des références illisibles)."""
    natural = []
    for w, h in sizes:
        if w * h > MAX_REFERENCE_PIXELS:
            k = (MAX_REFERENCE_PIXELS / (w * h)) ** 0.5
            w, h = w * k, h * k
        natural.append((w, h))
    per_token = bytes_per_token(inner_dim, transformer_format)
    budget = max(0.0, available_bytes - REFERENCE_MARGIN_MIB * 2**20) / per_token
    ref_budget = budget - width * height / 256 - MAX_SEQUENCE_LENGTH
    wanted = sum(w * h for w, h in natural) / 256
    scale = 1.0 if wanted <= ref_budget else max(0.0, ref_budget) / wanted
    out = []
    for w, h in natural:
        k = scale ** 0.5
        if w * h * scale < MIN_REFERENCE_PIXELS:
            k = min(1.0, (MIN_REFERENCE_PIXELS / (w * h)) ** 0.5)
        out.append((max(16, int(w * k) // 16 * 16), max(16, int(h * k) // 16 * 16)))
    return out


def edit_framing(size: tuple[int, int], width: int, height: int) -> str | None:
    """Une référence unique a-t-elle le cadrage de l'image produite (même proportions, à
    un jeton ou 3 % près) ? « crop » : elle la dépasse de moins d'un jeton et il suffit de
    la recadrer au centre ; « resize » : elle doit être mise à l'échelle puis recadrée ;
    None : autre cadrage, la référence garde son prétraitement ordinaire.

    Le modèle recopie une référence position par position (RoPE) : quand ses jetons
    n'ont pas l'échelle de ceux de l'image produite, la personne et le décor sortent
    zoomés et décalés (FLUX 3, sortie de 2,6 Mpx : SSIM du décor 0,73 au lieu de 0,89).
    FLUX.2 Klein recompose le décor de la même façon quand la référence est ramenée à
    1 Mpx (voir `Flux2Klein._edit_reference`)."""
    rw, rh = size
    scale = max(width / rw, height / rh)  # couvrir l'image produite
    cw, ch = rw * scale, rh * scale  # avant le recadrage
    if cw - width > max(16, 0.03 * width) or ch - height > max(16, 0.03 * height):
        return None
    if width <= rw < width + 16 and height <= rh < height + 16:
        return "crop"
    return "resize"


def fit_to_output(image, width: int, height: int):
    """Référence au cadrage de l'image produite, mise exactement à sa taille."""
    from PIL import Image

    if edit_framing(image.size, width, height) == "resize":
        scale = max(width / image.width, height / image.height)
        image = image.resize((max(width, round(image.width * scale)),
                              max(height, round(image.height * scale))),
                             Image.Resampling.LANCZOS)
    left, top = (image.width - width) // 2, (image.height - height) // 2
    return image.crop((left, top, left + width, top + height))


def _unchanged(image, target_area=None):
    """Remplace `_resize_to_target_area` du pipeline : référence laissée à sa taille."""
    return image


def denoise_need_bytes(width: int, height: int, ref_sizes: list[tuple[int, int]],
                       inner_dim: int, transformer_format: str | None = None) -> float:
    """VRAM que le débruitage réserve en plus des poids (estimation, voir plus haut)."""
    tokens = (width * height + sum(w * h for w, h in ref_sizes)) / 256 + MAX_SEQUENCE_LENGTH
    return (tokens * bytes_per_token(inner_dim, transformer_format)
            + REFERENCE_MARGIN_MIB * 2**20)


def vram_warning(need: float, available: float, others: float) -> str | None:
    """Message affiché dans l'éditeur quand le débruitage ne tient pas dans la VRAM
    libre (au-delà d'une tolérance de 256 Mio, l'estimation restant approchée)."""
    short = need - available
    if short <= 256 * 2**20:
        return None

    def go(n: float) -> str:
        return f"{max(0.0, n) / 2**30:.1f}".replace(".", ",")

    return (f"VRAM insuffisante pour la dernière image : il manque ~{go(short)} Go "
            f"(autres applications : {go(others)} Go). Le calcul déborde "
            f"en RAM partagée et devient 5 à 10 fois plus lent. Fermer des applications "
            f"qui utilisent le GPU, réduire la taille de l'image ou des références, ou "
            f"choisir un modèle plus léger.")


TEXT_ENCODER_LAYERS = (9, 18, 27)


def ensure_downloaded(model_id: str, models_dir: Path) -> Path:
    """Télécharge (ou retrouve en cache) le modèle et renvoie son dossier local."""
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            model_id,
            allow_patterns=DOWNLOAD_PATTERNS,
            cache_dir=models_dir / "huggingface",
        )
    )


# Seules les couches 9, 18 et 27 de l'encodeur (36 couches) sont utilisées : les
# suivantes sont retirées (−20 % de calcul et de mémoire, embeddings identiques au
# bit près). La couche 27 est conservée car `hidden_states[27]` est son *entrée* ;
# le dernier état caché renvoyé par transformers est normalisé, il ne doit pas
# tomber sur une couche utilisée.
TEXT_ENCODER_KEEP_LAYERS = max(TEXT_ENCODER_LAYERS) + 1


def kept_tensor(component: str, tensor_name: str,
                keep_layers: int = TEXT_ENCODER_KEEP_LAYERS) -> bool:
    """Le tenseur est-il chargé ? (couches de l'encodeur au-delà de `keep_layers` : non)"""
    if component != "text_encoder":
        return True
    if tensor_name.startswith("model.layers."):
        return int(tensor_name.split(".")[2]) < keep_layers
    return not tensor_name.startswith(("model.norm.", "lm_head.", "model.visual."))


def component_sizes_mib(model_dir: Path) -> dict[str, int]:
    """Taille BF16 des poids réellement chargés d'un dépôt diffusers."""
    from fresque.pipelines.sources import DiffusersSource

    return DiffusersSource(model_dir).sizes_mib()


def truncate_text_encoder(text_encoder, keep_layers: int = TEXT_ENCODER_KEEP_LAYERS) -> None:
    """Retire les couches de l'encodeur postérieures à la dernière utilisée."""
    text_encoder.model.layers = text_encoder.model.layers[:keep_layers]
    text_encoder.config.num_hidden_layers = keep_layers


@dataclass
class StageTimings:
    encode_s: float = 0.0
    encode_cached: bool = False
    denoise_s: float = 0.0
    decode_s: float = 0.0
    transfer_s: float = 0.0  # déplacements RAM ↔ VRAM, inclus dans les étapes

    @property
    def total_s(self) -> float:
        return self.encode_s + self.denoise_s + self.decode_s


@dataclass
class GenerationResult:
    images: list  # PIL.Image
    load_s: float
    timings: list[StageTimings] = field(default_factory=list)
    vram_peak_mib: int | None = None
    vram_reserved_peak_mib: int | None = None
    ram_peak_mib: int = 0




_PREVIEW_FACTORS = None


def latent_preview(latents, width: int, height: int, max_side: int = 256) -> bytes:
    """Aperçu JPEG des latents empaquetés (1, jetons, 128) en cours de débruitage :
    projection linéaire vers RGB (un pixel par jeton, soit 1/16 de la taille), agrandie.
    Bien plus rapide qu'un décodage par le VAE."""
    import io
    import json

    import torch
    from PIL import Image

    global _PREVIEW_FACTORS
    if _PREVIEW_FACTORS is None:
        data = json.loads((Path(__file__).with_name("flux2_preview.json")).read_text("utf-8"))
        _PREVIEW_FACTORS = (torch.tensor(data["weights"]), torch.tensor(data["bias"]))
    weights, bias = _PREVIEW_FACTORS
    h, w = height // 16, width // 16
    tokens = latents[0, : h * w].float()
    rgb = tokens @ weights.to(tokens.device) + bias.to(tokens.device)
    pixels = ((rgb.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).reshape(h, w, 3).cpu()
    image = Image.fromarray(pixels.numpy())
    scale = max_side / max(h, w)
    image = image.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                         Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _pipeline_class():
    from diffusers import Flux2KleinPipeline

    class _Pipeline(Flux2KleinPipeline):
        """Le périphérique d'exécution est fixé par Fresque, pas déduit des modules
        (qui peuvent être répartis entre RAM et VRAM)."""

        fresque_device = None

        @property
        def _execution_device(self):
            return self.fresque_device or super()._execution_device

    return _Pipeline


class Flux2Klein:
    family = "flux2"
    # Étapes que seul FLUX.2 sait faire (guidage d'identité, carte de profondeur…).
    supports_flux2_only = True

    def __init__(
        self,
        source,
        strategy: str,
        *,
        formats: dict[str, str] | None = None,
        budget_mib: float | None = None,
        cache_dir: Path | None = None,
        quant_cache_dir: Path | None = None,
        vae_tile: int = 1024,
        components: tuple[str, ...] = COMPONENTS,
    ):
        """`source` : DiffusersSource ou FilesSource (voir `sources.py`), ou un dossier
        de dépôt diffusers.

        `components` : composants à charger (un worker dédié à l'encodage n'a pas
        besoin du transformer). Le VAE est toujours chargé — le débruitage utilise ses
        statistiques de normalisation — mais ne va sur le GPU que s'il décode."""
        import torch

        from fresque import quant_cache
        from fresque.pipelines.sources import DiffusersSource
        from fresque.quantize import quantize_module

        if isinstance(source, (str, Path)):
            source = DiffusersSource(Path(source))
        self.source = source
        self.model_name = source.name
        self.strategy = strategy
        self.components = tuple(components)
        loaded_quantizable = [c for c in QUANTIZABLE if c in self.components]
        self.formats = {c: "bf16" for c in loaded_quantizable} | {
            c: f for c, f in (formats or {}).items() if c in loaded_quantizable
        }
        self.cache = EmbeddingCache(cache_dir)
        # La révision (dossier snapshot) et le format de l'encodeur font partie de la
        # clé : un modèle mis à jour ou quantifié autrement n'a pas les mêmes embeddings.
        te_model, te_revision = source.ids("text_encoder")
        self._model_tag = {
            "model": te_model,
            "revision": te_revision,
            "text_encoder_format": self.formats.get("text_encoder", "none"),
        }

        # « cpu » n'est pas une quantification : l'encodeur tourne sur le CPU, en BF16 si
        # le processeur le calcule nativement, sinon en FP32 (voir cpu_compute_dtype).
        self.text_encoder_on_cpu = self.formats.get("text_encoder") == "cpu"
        if self.text_encoder_on_cpu:
            from fresque.hardware_profile import cpu_compute_dtype

            self.cpu_dtype = cpu_compute_dtype()
            self._model_tag["text_encoder_format"] = f"cpu-{str(self.cpu_dtype)[6:]}"
        quantized = {c: f for c, f in self.formats.items() if f not in ("bf16", "cpu")}
        if quantized and strategy not in ("gpu", "offload"):
            raise ValueError(f"quantification impossible avec la stratégie {strategy}")

        t0 = time.perf_counter()
        # Composants quantifiés déjà en cache : reconstruits vides puis remplis, ce qui
        # évite de lire leurs poids BF16 et de les quantifier à nouveau.
        cache_files = {
            name: quant_cache.cache_path(quant_cache_dir, *source.ids(name), name, fmt)
            for name, fmt in quantized.items()
        } if quant_cache_dir else {}
        self.from_cache = [n for n, p in cache_files.items() if p.is_file()]
        self.quant_cache_dir = quant_cache_dir  # aussi pour un changement d'encodeur
        sizes = source.sizes_mib()
        self.quantize_s = 0.0
        loaded = {}
        # Un composant à la fois, quantifié et envoyé sur le GPU avant de charger le
        # suivant : le transformer d'abord (le plus gros à convertir), l'encodeur en
        # dernier. Sinon la RAM cumule l'encodeur et le transformer en cours de
        # conversion (pic mesuré : 52 Go pour Klein 9B).
        order = ("transformer", "vae", "text_encoder")
        for name in sorted({*self.components, "vae"}, key=order.index):
            tq = time.perf_counter()
            if name in self.from_cache:
                module = source.empty(name)
                quant_cache.load_into(module, cache_files[name], quantized[name])
            else:
                module = source.load(name)
            if name in quantized:
                torch.cuda.empty_cache()
                before = torch.cuda.memory_allocated()
                if name in self.from_cache:
                    module.to("cuda")
                else:
                    quantize_module(module, quantized[name], "cuda")
                    if name in cache_files:
                        quant_cache.save(module, cache_files[name])
                    self.quantize_s += time.perf_counter() - tq
                sizes[name] = (torch.cuda.memory_allocated() - before) // metrics.MIB
                if strategy == "offload":
                    module.to("cpu")
                    torch.cuda.empty_cache()
            elif name == "text_encoder" and self.text_encoder_on_cpu:
                module.to(self.cpu_dtype)  # paramètre par paramètre : pas de double copie
            loaded[name] = module
            gc.collect()  # libère tout de suite les poids temporaires de la conversion
        scheduler, tokenizer = source.parts()
        pipe = self._make_pipe(scheduler, tokenizer, loaded, source)
        # Décodage par tuiles : ne se déclenche qu'au-delà de `vae_tile` pixels et
        # plafonne le pic de VRAM du VAE (sans tuiles, 1536² réserve ~17,8 Go).
        pipe.vae.enable_tiling()
        pipe.vae.tile_sample_min_size = vae_tile
        pipe.vae.tile_latent_min_size = vae_tile // pipe.vae_scale_factor
        self.vae_tile = vae_tile
        self.pipe = pipe
        gpu_components = [
            n for n in self.components
            if not (n == "text_encoder" and self.text_encoder_on_cpu)
        ]
        modules = {n: getattr(pipe, n) for n in gpu_components}
        sizes = {n: s for n, s in sizes.items() if n in gpu_components}
        self.sizes_mib = sizes

        self.residency: Residency | None = None
        if strategy in ("gpu", "offload"):
            pipe.fresque_device = torch.device("cuda")
            budget = float("inf") if strategy == "gpu" else budget_mib
            self.residency = Residency(modules, sizes, budget, release=torch.cuda.empty_cache)
            if strategy == "gpu":  # en offload, tout part de la RAM
                for name in gpu_components:
                    self.residency.ensure(name)
        elif strategy == "sequential":
            pipe.enable_sequential_cpu_offload()
        else:
            pipe.fresque_device = torch.device("cpu")
        self.device = pipe._execution_device
        self._loras = None  # LoraManager, créé au premier LoRA demandé
        self.vram_warning: str | None = None  # dernier débruitage trop grand
        self.load_s = time.perf_counter() - t0

    @staticmethod
    def _make_pipe(scheduler, tokenizer, loaded: dict, source):
        pipe = _pipeline_class()(
            scheduler=scheduler, vae=loaded["vae"], tokenizer=tokenizer,
            text_encoder=loaded.get("text_encoder"), transformer=loaded.get("transformer"),
            is_distilled=source.distilled,
        )
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def memory_report(self) -> list[dict]:
        """Mémoire occupée par le modèle, ses LoRA et le cache des prompts."""
        from fresque.metrics import memory_item, module_memory, tensors_memory

        items = []
        for name in ("text_encoder", "transformer", "vae"):
            module = getattr(self.pipe, name, None)
            if module is None:
                continue
            fmt = self.formats.get(name, "bf16")
            if name == "text_encoder" and self.text_encoder_on_cpu:
                fmt = f"CPU {str(self.cpu_dtype)[6:]}"
            items.append(memory_item(name, "model", fmt, module_memory(module)))
        if self._loras is not None:
            items += self._loras.memory()
        cached = list(self.cache._memory.values())
        if cached:
            items.append(memory_item("prompts", "cache", f"{len(cached)} prompt(s)",
                                     tensors_memory(cached)))
        return items

    def _ensure(self, name: str) -> None:
        if self.residency:
            self.residency.ensure(name)

    def release_vram(self) -> None:
        """Renvoie les modèles en RAM : ils reviennent sur le GPU à la tâche suivante."""
        if self.residency:
            self.residency.release_all()

    @property
    def text_encoder_name(self) -> str | None:
        """Fichier de l'encodeur de texte utilisé (métadonnées, journal)."""
        return getattr(self.source, "text_encoder_name", None)

    def set_text_encoder(self, name: str | None) -> bool:
        """Remplace l'encodeur de texte (None : choix automatique du catalogue) sans
        recharger le transformer ni le VAE ; même format (BF16, quantifié, CPU) que
        l'encodeur remplacé : même architecture, donc même taille. Renvoie True si un
        autre encodeur a été chargé. Lève `catalog.TextEncoderError` s'il est absent
        ou incompatible, NotImplementedError si seul un rechargement complet le peut."""
        import logging

        import torch

        from fresque import quant_cache
        from fresque.quantize import quantize_module

        source = self.source.with_text_encoder(name)
        ids = source.ids("text_encoder")
        if ids == self.source.ids("text_encoder"):
            self.source = source
            return False
        if "text_encoder" in self.components:
            if self.strategy == "sequential":
                raise NotImplementedError("stratégie « sequential » : rechargement complet")
            t0 = time.perf_counter()
            # L'ancien encodeur est libéré sans repasser par la RAM.
            if self.residency:
                self.residency.resident.pop("text_encoder", None)
            self.pipe.text_encoder = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            fmt = self.formats.get("text_encoder", "bf16")
            quantized = fmt not in ("bf16", "cpu")
            cache_file = quant_cache.cache_path(self.quant_cache_dir, *ids, "text_encoder", fmt) \
                if quantized and self.quant_cache_dir else None
            size = source.sizes_mib()["text_encoder"]
            if quantized:
                before = torch.cuda.memory_allocated()
                if cache_file is not None and cache_file.is_file():
                    module = source.empty("text_encoder")
                    quant_cache.load_into(module, cache_file, fmt)
                    module.to("cuda")
                else:
                    module = source.load("text_encoder")
                    quantize_module(module, fmt, "cuda")
                    if cache_file is not None:
                        quant_cache.save(module, cache_file)
                size = (torch.cuda.memory_allocated() - before) // metrics.MIB
                if self.strategy == "offload":
                    module.to("cpu")
                    torch.cuda.empty_cache()
            else:
                module = source.load("text_encoder")
                if self.text_encoder_on_cpu:
                    module.to(self.cpu_dtype)
            gc.collect()
            self.pipe.text_encoder = module
            if self.residency and not self.text_encoder_on_cpu:
                self.residency.modules["text_encoder"] = module
                self.residency.sizes["text_encoder"] = size
                self.sizes_mib["text_encoder"] = size
                if self.strategy == "gpu":
                    self.residency.ensure("text_encoder")
            logging.getLogger("fresque.engine").info(
                "encodeur de texte : %s → %s (%.1f s)", self.source.text_encoder_name,
                source.text_encoder_name, time.perf_counter() - t0)
        self.source = source
        # Embeddings mis en cache par encodeur : clé de cet encodeur.
        self._model_tag["model"], self._model_tag["revision"] = ids
        return True

    def _transformer_format(self) -> str | None:
        """Format du transformer, qui fixe la VRAM du débruitage par jeton (voir
        `bytes_per_token`)."""
        return getattr(self, "formats", {}).get("transformer")

    def _fit_references(self, images, width: int, height: int):
        """Réduit les références si le débruitage risque de dépasser la VRAM libre
        (sous Windows, un dépassement ne fait pas d'erreur : il déborde en RAM
        partagée et le débruitage devient 5 à 6 fois plus lent)."""
        import logging

        import torch

        if self.residency is None or not torch.cuda.is_available():
            return images
        free, _ = torch.cuda.mem_get_info()
        available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        cfg = self.pipe.transformer.config
        sizes = fit_references([im.size for im in images], available_bytes=available,
                               width=width, height=height,
                               inner_dim=cfg.num_attention_heads * cfg.attention_head_dim,
                               transformer_format=self._transformer_format())
        out = []
        for im, size in zip(images, sizes, strict=True):
            if size[0] * size[1] < im.size[0] * im.size[1] * 0.95:
                logging.getLogger("fresque.engine").info(
                    "référence réduite %s → %s (VRAM libre : %d Mio)", im.size, size,
                    available >> 20)
                im = im.resize(size, resample=3)  # bicubique
            out.append(im)
        return out

    def _edit_reference(self, images, width: int, height: int):
        """Référence d'édition au-delà de 1 Mpx : une référence unique au cadrage de
        l'image produite, quand celle-ci dépasse le plafond de 1 Mpx des références, est
        mise exactement à sa taille (voir `edit_framing`) au lieu d'être ramenée à 1 Mpx.
        Ramenée à 1 Mpx, le modèle recompose le décor et décale la personne (essais,
        sortie 1440 × 1792 : SSIM du décor 0,62 → 0,96 sur Klein 4B, 0,72 → 0,97 sur
        Klein 9B ; débruitage 1,6 fois plus long).

        Renvoie [la référence mise à la taille], ou None : plusieurs références, autre
        cadrage, sortie sous 1 Mpx (prétraitement ordinaire, inchangé), ou référence
        trop grande pour la VRAM libre d'après `denoise_need_bytes` : elle déborderait en
        RAM partagée (Klein 9B en FP8, sortie 1152 × 1440 : débruitage de 8 s à 25 s,
        parfois plus de 150 s), on garde alors la référence ramenée à 1 Mpx."""
        import logging

        import torch

        if (len(images) != 1 or width * height <= MAX_REFERENCE_PIXELS
                or not edit_framing(images[0].size, width, height)):
            return None
        if self.residency is not None and torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            cfg = self.pipe.transformer.config
            need = denoise_need_bytes(width, height, [(width, height)],
                                      cfg.num_attention_heads * cfg.attention_head_dim,
                                      self._transformer_format())
            if vram_warning(need, available, 0.0):
                logging.getLogger("fresque.engine").info(
                    "référence d'édition ramenée à 1 Mpx : à %d×%d, elle déborderait de la "
                    "VRAM (besoin ~%d Mio, libre %d Mio)", width, height, need / 2**20,
                    available / 2**20)
                return None
        return [fit_to_output(images[0].convert("RGB"), width, height)]

    def _check_vram(self, width: int, height: int, images) -> None:
        """Prévient (journal et éditeur) quand le débruitage va déborder de la VRAM."""
        import logging

        import torch

        if not torch.cuda.is_available() or self.device.type != "cuda":
            return
        free, total = torch.cuda.mem_get_info()
        reserved = torch.cuda.memory_reserved()
        available = free + reserved - torch.cuda.memory_allocated()
        cfg = self.pipe.transformer.config
        need = denoise_need_bytes(width, height, [im.size for im in images or []],
                                  cfg.num_attention_heads * cfg.attention_head_dim,
                                  self._transformer_format())
        warning = vram_warning(need, available, total - free - reserved)
        if warning and warning != self.vram_warning:
            logging.getLogger("fresque.engine").warning("%s", warning)
        self.vram_warning = warning

    @staticmethod
    def _sync() -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # --- Étapes ---------------------------------------------------------------

    def encode(self, prompt: str, timings: StageTimings):
        import torch

        t0 = time.perf_counter()
        key = cache_key(
            **self._model_tag, prompt=prompt,
            max_sequence_length=MAX_SEQUENCE_LENGTH, layers=list(TEXT_ENCODER_LAYERS),
        )
        embeds = self.cache.get(key)
        timings.encode_cached = embeds is not None
        if embeds is None:
            if self.text_encoder_on_cpu:
                device = torch.device("cpu")
            else:
                self._ensure("text_encoder")
                device = self.device
            with torch.inference_mode():
                embeds, _ = self.pipe.encode_prompt(
                    prompt, device=device,
                    max_sequence_length=MAX_SEQUENCE_LENGTH,
                    text_encoder_out_layers=TEXT_ENCODER_LAYERS,
                )
            embeds = embeds.to(torch.bfloat16)
            self.cache.put(key, embeds)
        if self.text_encoder_on_cpu:
            # Embeddings rendus en RAM, sans toucher au GPU : l'encodage peut tourner
            # pendant un débruitage (voie d'encodage), qui les transfère lui-même.
            timings.encode_s = time.perf_counter() - t0
            return embeds.to(torch.bfloat16)
        embeds = embeds.to(self.device, torch.bfloat16)
        self._sync()
        timings.encode_s = time.perf_counter() - t0
        return embeds

    def _apply_loras(self, loras) -> None:
        """LoRA demandés appliqués au transformer (aucun : modèle d'origine)."""
        if loras or self._loras is not None:
            if self._loras is None:
                from fresque.lora import LoraManager

                self._loras = LoraManager(self.pipe.transformer, family=self.family)
            self._loras.apply(list(loras or []))

    def denoise(self, embeds, *, width, height, steps, guidance, seed, timings: StageTimings,
                progress=None, images=None, loras=None, identity=None, init_image=None,
                strength: float = 1.0):
        """`progress(fraction, aperçu)` est appelé après chaque étape de débruitage,
        avec un aperçu JPEG de l'image en cours (voir `latent_preview`).
        `images` : images de référence (PIL), encodées par le VAE et ajoutées à la
        séquence du transformer (édition d'image, multi-référence).
        `loras` : [(chemin, force)] appliqués au transformer (aucun : modèle d'origine).
        `identity` : guidage d'identité (`fresque.identity.IdentityGuide`), appliqué
        aux étapes où il est actif.
        `init_image` (PIL, à la taille demandée) : img2img. L'image est encodée, bruitée
        au niveau `strength` (0 → inchangée, 1 → bruit pur) puis débruitée en `steps`
        étapes de `strength` à 0 : seuls les détails fins sont refaits."""
        import torch

        t0 = time.perf_counter()
        if images and self.residency:
            # Chaque référence allonge la séquence (≈ 4 000 jetons par mégapixel) : on
            # libère la place de l'encodeur, inutile pendant le débruitage.
            self.residency.evict("text_encoder")
        self._ensure("transformer")
        self._apply_loras(loras)
        if images or identity is not None:
            self._ensure("vae")  # encodage des références, décodage du guidage
        edit = self._edit_reference(images, width, height) if images else None
        if edit:
            images = edit
        elif images:
            images = self._fit_references(images, width, height)
        self._check_vram(width, height, images)
        # Les embeddings peuvent venir d'un autre worker (reçus en RAM).
        embeds = embeds.to(self.device, torch.bfloat16)
        # Générateur CPU : même graine → même image, quelle que soit la machine.
        generator = torch.Generator("cpu").manual_seed(seed)

        # Aperçu : l'image *prédite* x0 = x_t − σ·v, que le planificateur (Euler, flow
        # matching) calcule implicitement. Les latents x_t eux-mêmes restent dominés par
        # le bruit jusqu'à la dernière des 4 étapes.
        scheduler = self.pipe.scheduler
        predicted = {}
        original_step = scheduler.step

        def step_and_predict(model_output, timestep, sample, *args, **kwargs):
            out = original_step(model_output, timestep, sample, *args, **kwargs)
            if progress is not None or identity is not None:
                sigma = scheduler.sigmas[scheduler.step_index - 1]
                predicted["x0"] = sample - sigma * model_output
            return out

        def on_step(_pipe, index, _timestep, tensors):
            if (identity is not None and identity.active(index, steps)
                    and "x0" in predicted):
                sigma_next = float(scheduler.sigmas[scheduler.step_index])
                tensors["latents"] = identity(self.pipe.vae, self._unpack, predicted["x0"],
                                              tensors["latents"], sigma_next, width, height)
            if progress is not None:
                preview = None
                if index + 1 < steps:  # la dernière étape : l'image arrive juste après
                    try:
                        x0 = predicted.pop("x0", None)
                        preview = latent_preview(
                            x0 if x0 is not None else tensors["latents"], width, height)
                    except Exception:  # un aperçu raté ne doit pas faire échouer l'étape
                        preview = None
                progress((index + 1) / steps, preview)
            return tensors

        start = None
        if init_image is not None and strength < 1.0:
            start = self._noised_start(init_image, width, height, strength, generator)
            sigmas = torch.linspace(strength, 0.0, steps + 1)[:-1]
            original_set = scheduler.set_timesteps

            @functools.wraps(original_set)  # même signature : le pipeline la consulte
            def set_timesteps(*args, **kwargs):
                # Calendrier du pipeline remplacé par celui de l'img2img (de `strength`
                # à 0, sans décalage : le bruit ajouté est exactement celui de `start`).
                original_set(*args, **kwargs)
                device = scheduler.sigmas.device
                scheduler.timesteps = (sigmas * scheduler.config.num_train_timesteps).to(device)
                scheduler.sigmas = torch.cat([sigmas, torch.zeros(1)]).to(device)

            scheduler.set_timesteps = set_timesteps
        scheduler.step = step_and_predict
        processor = self.pipe.image_processor
        if edit:
            # Le pipeline ramène toute référence à 1 Mpx : plafond levé pour la référence
            # d'édition, déjà à la taille de l'image produite.
            processor._resize_to_target_area = _unchanged
        try:
            latents = self.pipe(
                prompt=None, prompt_embeds=embeds,
                width=width, height=height,
                num_inference_steps=steps, guidance_scale=guidance,
                generator=generator, output_type="latent",
                callback_on_step_end=on_step,
                callback_on_step_end_tensor_inputs=["latents"],
                image=list(images) if images else None,
                latents=start,
            ).images
        finally:
            del scheduler.step  # retour à la méthode de la classe
            processor.__dict__.pop("_resize_to_target_area", None)
            if start is not None:
                del scheduler.set_timesteps
        self._sync()
        timings.denoise_s = time.perf_counter() - t0
        return latents

    def _noised_start(self, image, width: int, height: int, strength: float, generator):
        """Latents de départ de l'img2img : l'image encodée par le VAE (normalisée comme
        les latents du pipeline), mélangée au bruit au niveau `strength`."""
        import torch

        self._ensure("vae")
        vae = self.pipe.vae
        if image.size != (width, height):
            raise ValueError(f"image de départ {image.size} ≠ {width}×{height}")
        pixels = self.pipe.image_processor.preprocess(image.convert("RGB"), height=height,
                                                      width=width)
        with torch.inference_mode():
            clean = self.pipe._encode_vae_image(pixels.to(self.device, vae.dtype),
                                                generator=generator)
        noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32)
        start = (1 - strength) * clean.float() + strength * noise.to(clean.device)
        return start.to(torch.bfloat16)

    def _unpack(self, tokens, h: int, w: int):
        """Jetons empaquetés (1, h·w, 128), en ordre de lecture → latents du VAE
        (1, 32, 2h, 2w), comme à la fin du pipeline."""
        vae = self.pipe.vae
        lat = tokens.reshape(1, h, w, -1).permute(0, 3, 1, 2)
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
        import torch

        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps
                         ).to(lat.device, lat.dtype)
        return self.pipe._unpatchify_latents(lat * std + mean)

    def decode(self, latents, timings: StageTimings):
        import torch

        t0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # rend la réserve du débruitage avant le pic du VAE
        self._ensure("vae")
        vae = self.pipe.vae
        with torch.inference_mode():
            pixels = vae.decode(latents.to(self.device, vae.dtype), return_dict=False)[0]
            image = self.pipe.image_processor.postprocess(pixels, output_type="pil")[0]
        del pixels
        if torch.cuda.is_available():
            # Le VAE réserve jusqu'à ~4,4 Go à 1024² : on les rend au pilote pour ne pas
            # rester au bord de la VRAM physique entre deux images.
            torch.cuda.empty_cache()
        self._sync()
        timings.decode_s = time.perf_counter() - t0
        return image

    # --- Enchaînement ---------------------------------------------------------

    def generate(
        self,
        prompt: str,
        *,
        width: int = 1024,
        height: int = 1024,
        steps: int = DEFAULT_STEPS,
        guidance: float = DEFAULT_GUIDANCE,
        seed: int = 0,
        runs: int = 1,
    ) -> GenerationResult:
        result = GenerationResult(images=[], load_s=self.load_s)
        metrics.reset_vram_peak()
        for i in range(runs):
            t = StageTimings()
            before = self.residency.transfer_s if self.residency else 0.0
            embeds = self.encode(prompt, t)
            latents = self.denoise(
                embeds, width=width, height=height, steps=steps,
                guidance=guidance, seed=seed + i, timings=t,
            )
            result.images.append(self.decode(latents, t))
            t.transfer_s = (self.residency.transfer_s if self.residency else 0.0) - before
            result.timings.append(t)
        result.vram_peak_mib = metrics.peak_vram_mib()
        result.vram_reserved_peak_mib = metrics.peak_vram_reserved_mib()
        result.ram_peak_mib = metrics.peak_ram_mib()
        return result

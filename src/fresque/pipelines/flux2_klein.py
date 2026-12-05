"""FLUX.2 [klein] via diffusers, découpé en trois étapes (Phase 1).

  encode  : prompt → embeddings (encodeur de texte Qwen3), mis en cache
  denoise : embeddings → latents (transformer)
  decode  : latents → image (VAE)

La variante 4B est distillée : 4 étapes, guidance 1.0.
"""

from __future__ import annotations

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


def _kept(component: str, tensor_name: str) -> bool:
    if component != "text_encoder":
        return True
    if tensor_name.startswith("model.layers."):
        return int(tensor_name.split(".")[2]) < TEXT_ENCODER_KEEP_LAYERS
    return not tensor_name.startswith(("model.norm.", "lm_head."))


def component_sizes_mib(model_dir: Path) -> dict[str, int]:
    """Taille BF16 des poids réellement chargés, lue dans les en-têtes safetensors."""
    import json
    import struct

    sizes = {}
    for name in COMPONENTS:
        total = 0
        for f in (model_dir / name).glob("*.safetensors"):
            with open(f, "rb") as fh:
                (length,) = struct.unpack("<Q", fh.read(8))
                header = json.loads(fh.read(length))
            for tensor, info in header.items():
                if tensor != "__metadata__" and _kept(name, tensor):
                    start, end = info["data_offsets"]
                    total += end - start
        sizes[name] = total // metrics.MIB
    return sizes


def truncate_text_encoder(text_encoder) -> None:
    """Retire les couches de l'encodeur postérieures à la dernière utilisée."""
    text_encoder.model.layers = text_encoder.model.layers[:TEXT_ENCODER_KEEP_LAYERS]
    text_encoder.config.num_hidden_layers = TEXT_ENCODER_KEEP_LAYERS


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


def _empty_component(name: str, model_dir: Path):
    """Composant construit sans poids (paramètres sur `meta`), mais avec ses buffers
    non persistants calculés (ex. fréquences rotatives de l'encodeur)."""
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers=False):
        if name == "transformer":
            from diffusers import Flux2Transformer2DModel

            cfg = Flux2Transformer2DModel.load_config(model_dir / "transformer")
            return Flux2Transformer2DModel.from_config(cfg)
        if name == "text_encoder":
            from transformers import AutoConfig, Qwen3ForCausalLM

            model = Qwen3ForCausalLM(AutoConfig.from_pretrained(model_dir / "text_encoder"))
            truncate_text_encoder(model)
            return model
    raise ValueError(f"composant non pris en charge par le cache : {name}")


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
    def __init__(
        self,
        model_dir: Path,
        strategy: str,
        *,
        formats: dict[str, str] | None = None,
        budget_mib: float | None = None,
        cache_dir: Path | None = None,
        quant_cache_dir: Path | None = None,
        vae_tile: int = 1024,
        components: tuple[str, ...] = COMPONENTS,
    ):
        """`components` : composants à charger (un worker dédié à l'encodage n'a pas
        besoin du transformer). Le VAE est toujours chargé — le débruitage utilise ses
        statistiques de normalisation — mais ne va sur le GPU que s'il décode."""
        import torch

        from fresque import quant_cache
        from fresque.quantize import quantize_module

        self.strategy = strategy
        self.components = tuple(components)
        loaded_quantizable = [c for c in QUANTIZABLE if c in self.components]
        self.formats = {c: "bf16" for c in loaded_quantizable} | {
            c: f for c, f in (formats or {}).items() if c in loaded_quantizable
        }
        self.cache = EmbeddingCache(cache_dir)
        # La révision (dossier snapshot) et le format de l'encodeur font partie de la
        # clé : un modèle mis à jour ou quantifié autrement n'a pas les mêmes embeddings.
        self._model_tag = {
            "model": model_dir.parent.parent.name,
            "revision": model_dir.name,
            "text_encoder_format": self.formats.get("text_encoder", "none"),
        }

        # « cpu » n'est pas une quantification : l'encodeur tourne en FP32 sur le CPU
        # (le BF16 y est émulé, ~5× plus lent, sur les processeurs sans AVX-512).
        self.text_encoder_on_cpu = self.formats.get("text_encoder") == "cpu"
        quantized = {c: f for c, f in self.formats.items() if f not in ("bf16", "cpu")}
        if quantized and strategy not in ("gpu", "offload"):
            raise ValueError(f"quantification impossible avec la stratégie {strategy}")

        t0 = time.perf_counter()
        # Composants quantifiés déjà en cache : reconstruits vides puis remplis, ce qui
        # évite de lire leurs poids BF16 et de les quantifier à nouveau.
        cache_files = {
            name: quant_cache.cache_path(
                quant_cache_dir, self._model_tag["model"], self._model_tag["revision"], name, fmt
            )
            for name, fmt in quantized.items()
        } if quant_cache_dir else {}
        self.from_cache = [n for n, p in cache_files.items() if p.is_file()]
        preloaded = {}
        for name in self.from_cache:
            module = _empty_component(name, model_dir)
            quant_cache.load_into(module, cache_files[name], quantized[name])
            preloaded[name] = module

        skipped = {c: None for c in QUANTIZABLE if c not in self.components}
        pipe = _pipeline_class().from_pretrained(
            model_dir, dtype=torch.bfloat16, **preloaded, **skipped
        )
        pipe.set_progress_bar_config(disable=True)
        # Décodage par tuiles : ne se déclenche qu'au-delà de `vae_tile` pixels et
        # plafonne le pic de VRAM du VAE (sans tuiles, 1536² réserve ~17,8 Go).
        pipe.vae.enable_tiling()
        pipe.vae.tile_sample_min_size = vae_tile
        pipe.vae.tile_latent_min_size = vae_tile // pipe.vae_scale_factor
        self.vae_tile = vae_tile
        self.pipe = pipe
        # Ceux du cache sont construits déjà tronqués.
        if "text_encoder" in self.components and "text_encoder" not in preloaded:
            truncate_text_encoder(pipe.text_encoder)
        if self.text_encoder_on_cpu:
            pipe.text_encoder.to(torch.float32)
        gpu_components = [
            n for n in self.components
            if not (n == "text_encoder" and self.text_encoder_on_cpu)
        ]
        modules = {n: getattr(pipe, n) for n in gpu_components}
        sizes = {n: s for n, s in component_sizes_mib(model_dir).items() if n in gpu_components}

        self.quantize_s = 0.0
        for name, fmt in quantized.items():
            tq = time.perf_counter()
            torch.cuda.empty_cache()
            before = torch.cuda.memory_allocated()
            if name in preloaded:
                modules[name].to("cuda")
            else:
                quantize_module(modules[name], fmt, "cuda")
                if name in cache_files:
                    quant_cache.save(modules[name], cache_files[name])
                self.quantize_s += time.perf_counter() - tq
            sizes[name] = (torch.cuda.memory_allocated() - before) // metrics.MIB
            if strategy == "offload":
                modules[name].to("cpu")
                torch.cuda.empty_cache()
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
        self.load_s = time.perf_counter() - t0

    def _ensure(self, name: str) -> None:
        if self.residency:
            self.residency.ensure(name)

    def release_vram(self) -> None:
        """Renvoie les modèles en RAM : ils reviennent sur le GPU à la tâche suivante."""
        if self.residency:
            self.residency.release_all()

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
        embeds = embeds.to(self.device, torch.bfloat16)
        self._sync()
        timings.encode_s = time.perf_counter() - t0
        return embeds

    def denoise(self, embeds, *, width, height, steps, guidance, seed, timings: StageTimings,
                progress=None):
        """`progress(fraction)` est appelé après chaque étape de débruitage."""
        import torch

        t0 = time.perf_counter()
        self._ensure("transformer")
        # Les embeddings peuvent venir d'un autre worker (reçus en RAM).
        embeds = embeds.to(self.device, torch.bfloat16)
        # Générateur CPU : même graine → même image, quelle que soit la machine.
        generator = torch.Generator("cpu").manual_seed(seed)

        def on_step(_pipe, index, _timestep, tensors):
            if progress is not None:
                progress((index + 1) / steps)
            return tensors

        latents = self.pipe(
            prompt=None, prompt_embeds=embeds,
            width=width, height=height,
            num_inference_steps=steps, guidance_scale=guidance,
            generator=generator, output_type="latent",
            callback_on_step_end=on_step,
        ).images
        self._sync()
        timings.denoise_s = time.perf_counter() - t0
        return latents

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

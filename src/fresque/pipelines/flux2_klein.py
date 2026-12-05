"""FLUX.2 [klein] via diffusers — pipeline monolithique (Phase 1).

La variante 4B est distillée : 4 étapes, guidance 1.0.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from fresque import metrics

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

DEFAULT_STEPS = 4
DEFAULT_GUIDANCE = 1.0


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


def component_sizes_mib(model_dir: Path) -> dict[str, int]:
    """Taille des poids de chaque composant, lue sur le disque."""
    sizes = {}
    for name in COMPONENTS:
        files = (model_dir / name).glob("*.safetensors")
        sizes[name] = sum(f.stat().st_size for f in files) // metrics.MIB
    return sizes


@dataclass
class GenerationResult:
    images: list  # PIL.Image
    load_s: float
    gen_s: list[float] = field(default_factory=list)
    vram_peak_mib: int | None = None
    ram_peak_mib: int = 0


class Flux2Klein:
    def __init__(self, model_dir: Path, strategy: str):
        import torch
        from diffusers import Flux2KleinPipeline

        self.strategy = strategy
        t0 = time.perf_counter()
        pipe = Flux2KleinPipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
        if strategy == "gpu":
            pipe.to("cuda")
        elif strategy == "offload":
            pipe.enable_model_cpu_offload()
        elif strategy == "sequential":
            pipe.enable_sequential_cpu_offload()
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        self.load_s = time.perf_counter() - t0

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
        import torch

        result = GenerationResult(images=[], load_s=self.load_s)
        metrics.reset_vram_peak()
        for i in range(runs):
            # Générateur CPU : même graine → même image, quelle que soit la machine.
            generator = torch.Generator("cpu").manual_seed(seed + i)
            t0 = time.perf_counter()
            image = self.pipe(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
            ).images[0]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            result.gen_s.append(time.perf_counter() - t0)
            result.images.append(image)
        result.vram_peak_mib = metrics.peak_vram_mib()
        result.ram_peak_mib = metrics.peak_ram_mib()
        return result

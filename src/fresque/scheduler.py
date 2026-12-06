"""Planificateur : choisit le format (quantification) de chaque composant et la
stratégie mémoire d'un pipeline sur une machine.

v1 : chaque combinaison de formats reçoit un coût (perte de qualité, gain de vitesse,
placement en mémoire) ; la moins coûteuse est retenue.

Coûts établis sur FLUX.2 Klein 4B / RTX 5070 Ti (voir SUIVI §7) :
  - quantifier ne fait gagner que de la VRAM (calcul en BF16 après décompression),
    sauf le FP8 natif (Ada/Blackwell) qui accélère aussi le débruitage (~12 %) ;
  - visuellement, INT8 et FP8 sont indiscernables du BF16, NF4 un peu moins fidèle ;
  - l'encodeur de texte est moins sensible que le transformer.
"""

from __future__ import annotations

import importlib.util
import itertools
from dataclasses import dataclass, field

STRATEGIES = ("gpu", "offload", "sequential", "cpu")


@dataclass(frozen=True)
class FormatSpec:
    name: str
    min_cc: tuple[int, int]  # compute capability minimale
    quality_cost: float
    backend: str | None  # module Python requis


FORMATS: dict[str, FormatSpec] = {
    "bf16": FormatSpec("bf16", (0, 0), 0.0, None),
    "int8wo": FormatSpec("int8wo", (7, 5), 1.0, "torchao"),  # INT8, poids seuls
    "fp8dyn": FormatSpec("fp8dyn", (8, 9), 1.0, "torchao"),  # FP8 natif (poids + activations)
    "nf4": FormatSpec("nf4", (7, 5), 3.0, "bitsandbytes"),
    # Pas une quantification : l'encodeur de texte tourne sur le CPU (BF16 ou FP32).
    "cpu": FormatSpec("cpu", (0, 0), 0.0, None),
}
CPU_ONLY_COMPONENTS = ("text_encoder",)  # composants qui peuvent tourner sur le CPU
# Encodeur sur CPU : libère la VRAM, mais un prompt nouveau coûte ~6 s sur un Ryzen
# 5800X (AVX2), contre ~3 s de va-et-vient en VRAM en offload. Il n'est donc retenu
# que si les alternatives sont nettement pires (ou s'il est imposé).
CPU_TEXT_ENCODER_COST = 2.0
# Processeur à BF16 natif (Zen 4/5…) : ~3,6× plus rapide, encodage de quelques secondes.
CPU_TEXT_ENCODER_COST_BF16 = 1.0

# Sensibilité de l'image à la quantification de chaque composant.
COMPONENT_WEIGHT = {"transformer": 1.0, "text_encoder": 0.5}
# Gains de vitesse mesurés (le débruitage s'exécute à chaque étape, l'encodage une
# fois par prompt nouveau).
SPEED_BONUS = {("transformer", "fp8dyn"): 1.0}
# Le chargement par blocs fait transiter tout le modèle par le bus PCIe à chaque
# étape : à réserver au cas où rien d'autre ne tient.
PLACEMENT_COST = {"gpu": 0.0, "offload": 1.0, "sequential": 8.0, "cpu": 0.0}

# Ratio taille quantifiée / taille BF16 par défaut ; les couches non linéaires
# (embeddings, normes) restent en BF16, d'où des ratios propres à chaque modèle.
DEFAULT_SIZE_FACTORS = {"bf16": 1.0, "int8wo": 0.55, "fp8dyn": 0.55, "nf4": 0.33, "cpu": 0.0}


# Marge de VRAM, calibrée sur la mémoire *réservée* par l'allocateur de PyTorch
# (FLUX.2 Klein 4B, RTX 5070 Ti). Le cache CUDA est vidé entre débruitage et VAE :
# le pic est le maximum des deux étapes, pas leur somme.
CUDA_OVERHEAD_MIB = 512  # contexte CUDA (~260 Mio mesurés) + noyaux chargés à la volée
DENOISE_RESERVE_MIB_PER_MP = 2048
# Réserve du VAE selon la taille des tuiles de décodage ; au-delà d'une tuile, le pic
# n'augmente plus avec la résolution.
VAE_TILE_RESERVE_MIB = {1024: 4400, 512: 1200}
# Les petites tuiles modifient légèrement l'image (~7/255 en moyenne) et coûtent ~0,2 s.
VAE_TILE_COST = {1024: 0.0, 512: 0.5}


def activation_margin_mib(width: int = 1024, height: int = 1024, vae_tile: int = 1024) -> int:
    """VRAM à garder libre en plus des poids. Une marge trop juste ne provoque pas
    d'erreur sous Windows : le pilote déborde en RAM partagée et tout devient 3 à 8
    fois plus lent."""
    megapixels = width * height / 2**20
    tile_fraction = min(1.0, width * height / vae_tile**2)
    vae = VAE_TILE_RESERVE_MIB[vae_tile] * tile_fraction
    return int(CUDA_OVERHEAD_MIB + max(DENOISE_RESERVE_MIB_PER_MP * megapixels, vae))


def available_formats(cc: tuple[int, int] | None) -> list[str]:
    """Formats utilisables : bibliothèque installée et architecture compatible."""
    out = []
    for spec in FORMATS.values():
        if spec.name == "cpu":  # placement, proposé à part pour les composants éligibles
            continue
        if spec.backend and importlib.util.find_spec(spec.backend) is None:
            continue
        if spec.name != "bf16" and (cc is None or cc < spec.min_cc):
            continue
        out.append(spec.name)
    return out


def choose_memory_strategy(budget_mib: float | None, component_mib: dict[str, int]) -> str:
    """Placement des composants, pour un budget de VRAM déjà diminué de la marge.

    - gpu        : tous les composants résident sur le GPU ;
    - offload    : un composant à la fois sur le GPU, les autres en RAM ;
    - sequential : chargement par blocs (le plus économe, le plus lent) ;
    - cpu        : pas de GPU utilisable.
    """
    if budget_mib is None:
        return "cpu"
    if sum(component_mib.values()) <= budget_mib:
        return "gpu"
    if max(component_mib.values(), default=0) <= budget_mib:
        return "offload"
    return "sequential"


@dataclass
class Plan:
    strategy: str
    formats: dict[str, str]
    est_mib: dict[str, int]
    budget_mib: int | None
    cost: float
    vae_tile: int = 1024
    cpu_dtype: str = "fp32"
    alternatives: list[tuple[float, str, dict[str, str]]] = field(default_factory=list)

    def describe(self) -> str:
        parts = ", ".join(
            f"{c}=cpu ({self.cpu_dtype.upper()}, RAM)" if f == "cpu"
            else f"{c}={f} (~{self.est_mib[c]} Mio)"
            for c, f in self.formats.items()
        )
        budget = f"{self.budget_mib} Mio" if self.budget_mib is not None else "aucun GPU"
        return f"{parts}, tuiles VAE {self.vae_tile} | budget VRAM {budget} → {self.strategy}"


def _cost(formats: dict[str, str], strategy: str, vae_tile: int = 1024,
          cpu_dtype: str = "fp32") -> float:
    cost = PLACEMENT_COST[strategy] + VAE_TILE_COST[vae_tile]
    for comp, fmt in formats.items():
        cost += COMPONENT_WEIGHT.get(comp, 1.0) * FORMATS[fmt].quality_cost
        cost -= SPEED_BONUS.get((comp, fmt), 0.0)
        if fmt == "cpu":
            cost += CPU_TEXT_ENCODER_COST_BF16 if cpu_dtype == "bf16" else CPU_TEXT_ENCODER_COST
    return cost


def plan_pipeline(
    bf16_mib: dict[str, int],
    *,
    vram_free_mib: int | None,
    cc: tuple[int, int] | None,
    width: int = 1024,
    height: int = 1024,
    quantizable: tuple[str, ...] = ("text_encoder", "transformer"),
    size_factors: dict[str, dict[str, float]] | None = None,
    allowed: list[str] | None = None,
    forced: dict[str, str] | None = None,
    ram_free_mib: int | None = None,
    cpu_dtype: str = "fp32",
) -> Plan:
    """Choisit formats et stratégie mémoire.

    `allowed` : formats autorisés (défaut : `available_formats(cc)`).
    `forced`  : formats imposés pour certains composants.
    `ram_free_mib` : RAM disponible ; l'encodeur sur CPU n'est proposé que s'il y tient
    largement. `cpu_dtype` : « bf16 » si le processeur le calcule nativement (taille et
    coût réduits), sinon « fp32 » (deux fois la taille BF16).
    """
    size_factors = size_factors or {}
    forced = forced or {}
    if vram_free_mib is None:
        formats = {c: forced.get(c, "bf16") for c in quantizable}
        return Plan("cpu", formats, dict(bf16_mib), None, 0.0)

    allowed = allowed if allowed is not None else available_formats(cc)

    def estimate(comp: str, fmt: str) -> int:
        factor = size_factors.get(comp, {}).get(fmt, DEFAULT_SIZE_FACTORS[fmt])
        return int(bf16_mib[comp] * factor)

    def options(comp: str) -> list[str]:
        if comp in forced:
            return [forced[comp]]
        factor = 1 if cpu_dtype == "bf16" else 2
        fits_ram = ram_free_mib is None or factor * bf16_mib[comp] <= 0.7 * ram_free_mib
        return allowed + (["cpu"] if comp in CPU_ONLY_COMPONENTS and fits_ram else [])

    choices = [options(c) for c in quantizable]
    candidates = []
    for vae_tile in VAE_TILE_RESERVE_MIB:
        budget = vram_free_mib - activation_margin_mib(width, height, vae_tile)
        for combo in itertools.product(*choices):
            formats = dict(zip(quantizable, combo, strict=True))
            sizes = {c: estimate(c, formats[c]) if c in formats else bf16_mib[c] for c in bf16_mib}
            strategy = choose_memory_strategy(budget, sizes)
            # Le chargement par blocs n'est supporté qu'en BF16 (hooks diffusers).
            if strategy == "sequential" and any(f != "bf16" for f in formats.values()):
                continue
            cost = _cost(formats, strategy, vae_tile, cpu_dtype)
            candidates.append((cost, sum(sizes.values()), -vae_tile, strategy, formats, sizes,
                               budget, vae_tile))

    if not candidates:  # tout est imposé et rien ne tient : on force le séquentiel BF16
        formats = {c: "bf16" for c in quantizable}
        tile = min(VAE_TILE_RESERVE_MIB)
        budget = vram_free_mib - activation_margin_mib(width, height, tile)
        cost = _cost(formats, "sequential", tile)
        return Plan("sequential", formats, dict(bf16_mib), budget, cost, tile)

    # À coût égal : le moins de VRAM, puis les plus grandes tuiles.
    candidates.sort(key=lambda c: c[:3])
    cost, _, _, strategy, formats, sizes, budget, vae_tile = candidates[0]
    alts = [(round(c[0], 2), c[3], c[4]) for c in candidates[1:4]]
    return Plan(strategy, formats, sizes, budget, round(cost, 2), vae_tile, cpu_dtype, alts)

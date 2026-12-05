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
}

# Sensibilité de l'image à la quantification de chaque composant.
COMPONENT_WEIGHT = {"transformer": 1.0, "text_encoder": 0.5}
# Gains de vitesse mesurés (le débruitage s'exécute à chaque étape, l'encodage une
# fois par prompt nouveau).
SPEED_BONUS = {("transformer", "fp8dyn"): 1.0}
PLACEMENT_COST = {"gpu": 0.0, "offload": 1.0, "sequential": 5.0, "cpu": 0.0}

# Ratio taille quantifiée / taille BF16 par défaut ; les couches non linéaires
# (embeddings, normes) restent en BF16, d'où des ratios propres à chaque modèle.
DEFAULT_SIZE_FACTORS = {"bf16": 1.0, "int8wo": 0.55, "fp8dyn": 0.55, "nf4": 0.33}


# Contexte CUDA (créé après la mesure de la VRAM libre) et réserve de l'allocateur
# de PyTorch au-delà de la mémoire réellement allouée.
CUDA_OVERHEAD_MIB = 1024


def activation_margin_mib(width: int = 1024, height: int = 1024) -> int:
    """VRAM à garder libre en plus des poids : activations du débruitage et du VAE
    (mesuré : ~2,5 Go à 1024×1024 sur FLUX.2 Klein 4B) + surcoût CUDA.
    Une marge trop juste ne provoque pas d'erreur sous Windows : le pilote déborde
    en RAM partagée et tout devient 3 à 8 fois plus lent."""
    megapixels = width * height / 2**20
    return int(CUDA_OVERHEAD_MIB + 768 + 1792 * megapixels)


def available_formats(cc: tuple[int, int] | None) -> list[str]:
    """Formats utilisables : bibliothèque installée et architecture compatible."""
    out = []
    for spec in FORMATS.values():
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
    alternatives: list[tuple[float, str, dict[str, str]]] = field(default_factory=list)

    def describe(self) -> str:
        parts = ", ".join(f"{c}={f} (~{self.est_mib[c]} Mio)" for c, f in self.formats.items())
        budget = f"{self.budget_mib} Mio" if self.budget_mib is not None else "aucun GPU"
        return f"{parts} | budget VRAM {budget} → {self.strategy}"


def _cost(formats: dict[str, str], strategy: str) -> float:
    cost = PLACEMENT_COST[strategy]
    for comp, fmt in formats.items():
        cost += COMPONENT_WEIGHT.get(comp, 1.0) * FORMATS[fmt].quality_cost
        cost -= SPEED_BONUS.get((comp, fmt), 0.0)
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
) -> Plan:
    """Choisit formats et stratégie mémoire.

    `allowed` : formats autorisés (défaut : `available_formats(cc)`).
    `forced`  : formats imposés pour certains composants.
    """
    size_factors = size_factors or {}
    forced = forced or {}
    if vram_free_mib is None:
        formats = {c: forced.get(c, "bf16") for c in quantizable}
        return Plan("cpu", formats, dict(bf16_mib), None, 0.0)

    allowed = allowed if allowed is not None else available_formats(cc)
    budget = vram_free_mib - activation_margin_mib(width, height)

    def estimate(comp: str, fmt: str) -> int:
        factor = size_factors.get(comp, {}).get(fmt, DEFAULT_SIZE_FACTORS[fmt])
        return int(bf16_mib[comp] * factor)

    choices = [[forced[c]] if c in forced else allowed for c in quantizable]
    candidates = []
    for combo in itertools.product(*choices):
        formats = dict(zip(quantizable, combo, strict=True))
        sizes = {c: estimate(c, formats[c]) if c in formats else bf16_mib[c] for c in bf16_mib}
        strategy = choose_memory_strategy(budget, sizes)
        # Le chargement par blocs n'est supporté qu'en BF16 (hooks diffusers).
        if strategy == "sequential" and any(f != "bf16" for f in formats.values()):
            continue
        candidates.append((_cost(formats, strategy), sum(sizes.values()), strategy, formats, sizes))

    if not candidates:  # tout est imposé et rien ne tient : on force le séquentiel BF16
        formats = {c: "bf16" for c in quantizable}
        return Plan("sequential", formats, dict(bf16_mib), budget, _cost(formats, "sequential"))

    candidates.sort(key=lambda c: (c[0], c[1]))
    cost, _, strategy, formats, sizes = candidates[0]
    alts = [(round(c[0], 2), c[2], c[3]) for c in candidates[1:4]]
    return Plan(strategy, formats, sizes, budget, round(cost, 2), alts)

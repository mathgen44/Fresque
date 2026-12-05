"""Planificateur : choisit quantification, stratégie mémoire et placement des étapes.

v0 (Phase 1) : choix de la stratégie mémoire d'un pipeline sur une seule machine.
"""

from __future__ import annotations

# VRAM gardée libre pour les activations, le VAE et le contexte CUDA.
ACTIVATION_MARGIN_MIB = 2048

STRATEGIES = ("gpu", "offload", "sequential", "cpu")


def choose_memory_strategy(vram_free_mib: int | None, component_mib: dict[str, int]) -> str:
    """Choisit comment placer les composants d'un pipeline en mémoire.

    - gpu        : tous les composants résident sur le GPU ;
    - offload    : un composant à la fois sur le GPU, les autres en RAM ;
    - sequential : chargement par blocs (le plus économe, le plus lent) ;
    - cpu        : pas de GPU utilisable.
    """
    if not vram_free_mib:
        return "cpu"
    budget = vram_free_mib - ACTIVATION_MARGIN_MIB
    if sum(component_mib.values()) <= budget:
        return "gpu"
    if max(component_mib.values(), default=0) <= budget:
        return "offload"
    return "sequential"

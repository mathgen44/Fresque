"""Mesures de performance : temps, pic de VRAM, pic de RAM du processus."""

from __future__ import annotations

import sys

import psutil

MIB = 1024 * 1024


def peak_ram_mib() -> int:
    """Pic de mémoire résidente du processus depuis son démarrage."""
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset // MIB
    import resource

    kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kib // 1024 if sys.platform != "darwin" else kib // MIB


def reset_vram_peak() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mib() -> int | None:
    """Pic de VRAM allouée par PyTorch (hors contexte CUDA, ~0,5 Go de plus)."""
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() // MIB


def peak_vram_reserved_mib() -> int | None:
    """Pic de VRAM réservée par l'allocateur : c'est elle qui, si elle dépasse la VRAM
    physique, provoque le débordement en RAM partagée sous Windows."""
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_reserved() // MIB

"""Mesures de performance : temps, pic de VRAM, pic de RAM du processus."""

from __future__ import annotations

import sys

import psutil

MIB = 1024 * 1024


class SystemSampler:
    """Charge de la machine, mesurée pour l'affichage en direct : CPU, RAM, GPU, VRAM.

    Mesures globales (toute la machine, pas seulement Fresque). Le GPU est lu par NVML ;
    sans GPU NVIDIA, les champs GPU restent vides."""

    def __init__(self):
        psutil.cpu_percent(None)  # la première mesure sert de point de départ
        self._handle = None
        self._nvml_failed = False

    def _gpu(self):
        if self._handle is None and not self._nvml_failed:
            try:
                import pynvml

                pynvml.nvmlInit()
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception:
                self._nvml_failed = True
        return self._handle

    def sample(self) -> dict:
        vm = psutil.virtual_memory()
        out = {"cpu": psutil.cpu_percent(None), "ram_used_mib": (vm.total - vm.available) // MIB,
               "ram_total_mib": vm.total // MIB}
        handle = self._gpu()
        if handle is not None:
            import pynvml

            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                out["gpu"] = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
                out["vram_used_mib"] = mem.used // MIB
                out["vram_total_mib"] = mem.total // MIB
                out["gpu_temp"] = float(pynvml.nvmlDeviceGetTemperature(
                    handle, pynvml.NVML_TEMPERATURE_GPU))
            except pynvml.NVMLError:
                pass
        return out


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

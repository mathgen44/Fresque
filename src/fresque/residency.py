"""Gestion de la résidence des modèles en VRAM.

Contrairement à `enable_model_cpu_offload` de diffusers, qui renvoie chaque modèle
en RAM dès que le suivant s'exécute, un modèle ne quitte ici le GPU que si la place
manque pour celui qu'on demande (éviction du moins récemment utilisé).
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any


class Residency:
    def __init__(
        self,
        modules: dict[str, Any],
        sizes_mib: dict[str, int],
        budget_mib: float,
        device: str = "cuda",
        offload_device: str = "cpu",
        release: Callable[[], None] | None = None,
    ):
        """`release` rend au pilote la mémoire libérée par une éviction
        (torch.cuda.empty_cache). Sans cela, l'allocateur de PyTorch garde la place
        de l'ancien modèle en réserve et le nouveau s'installe à côté : sous Windows,
        le pilote déborde alors en RAM partagée et tout ralentit fortement."""
        self.modules = modules
        self.sizes = sizes_mib
        self.budget = budget_mib
        self.device = device
        self.offload_device = offload_device
        self.release = release
        self.resident: OrderedDict[str, None] = OrderedDict()  # ordre LRU
        self.transfer_s = 0.0

    @property
    def used_mib(self) -> int:
        return sum(self.sizes[n] for n in self.resident)

    def _move(self, name: str, device: str) -> None:
        t0 = time.perf_counter()
        self.modules[name].to(device)
        self.transfer_s += time.perf_counter() - t0

    def evict(self, name: str) -> None:
        """Renvoie un modèle en RAM pour faire de la place (il reviendra au besoin)."""
        if name in self.resident:
            del self.resident[name]
            self._move(name, self.offload_device)
            if self.release:
                self.release()

    def release_all(self) -> None:
        """Renvoie tous les modèles en RAM (poste partagé qui se met en pause)."""
        while self.resident:
            name, _ = self.resident.popitem(last=False)
            self._move(name, self.offload_device)
        if self.release:
            self.release()

    def ensure(self, name: str) -> None:
        """Garantit que `name` est sur le GPU, en évinçant d'autres modèles si besoin."""
        if name in self.resident:
            self.resident.move_to_end(name)
            return
        need = self.sizes[name]
        evicted = False
        while self.resident and self.used_mib + need > self.budget:
            victim, _ = self.resident.popitem(last=False)
            self._move(victim, self.offload_device)
            evicted = True
        if evicted and self.release:
            self.release()
        self._move(name, self.device)
        self.resident[name] = None

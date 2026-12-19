"""Cache disque des composants quantifiés.

Le premier chargement quantifie le composant puis enregistre son state_dict ; les
suivants reconstruisent un modèle vide et y chargent directement les poids quantifiés,
sans lire ni quantifier les poids BF16.

Le chargement se fait avec `weights_only=True` : un fichier de cache (éventuellement
sur un partage réseau) ne peut pas exécuter de code.
"""

from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path

from fresque.scheduler import FORMATS

# À incrémenter quand la façon de quantifier change (couches exclues, granularité…).
# v2 : encodeur de texte tronqué à 28 couches.
SCHEME_VERSION = 2


def _backend_version(fmt: str) -> str:
    backend = FORMATS[fmt].backend
    return f"{backend}{importlib.metadata.version(backend)}" if backend else "none"


def cache_path(cache_dir: Path, model: str, revision: str, component: str, fmt: str) -> Path:
    import torch

    torch_ver = ".".join(torch.__version__.split("+")[0].split(".")[:2])
    name = f"{component}-{fmt}-s{SCHEME_VERSION}-torch{torch_ver}-{_backend_version(fmt)}.pt"
    return cache_dir / model / revision / name


def save(module, path: Path) -> None:
    """Écriture atomique : un chargement concurrent ne voit jamais un fichier partiel."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    torch.save(module.state_dict(), tmp)
    os.replace(tmp, path)


def load_into(module, path: Path, fmt: str, skip: tuple[str, ...] | None = None) -> None:
    """Charge les poids quantifiés dans `module`, construit avec des paramètres vides
    (`init_empty_weights(include_buffers=False)`). `skip` : couches non quantifiées,
    comme pour `quantize_module`."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if fmt == "nf4":
        state = _load_nf4_layers(module, state, skip)
    result = module.load_state_dict(state, assign=True, strict=False)
    if fmt != "nf4" and result.missing_keys:
        raise RuntimeError(f"cache incomplet {path.name} : {result.missing_keys[:5]}")
    if hasattr(module, "tie_weights"):
        module.tie_weights()  # rétablit le partage embeddings / tête de langage
    leftover = [n for n, p in module.named_parameters() if p.is_meta]
    if leftover:
        raise RuntimeError(f"paramètres non chargés depuis {path.name} : {leftover[:5]}")


def _load_nf4_layers(module, state: dict, skip: tuple[str, ...] | None = None) -> dict:
    """Recrée les couches Linear4bit à partir des poids compactés et de leurs
    métadonnées ; renvoie le reste du state_dict."""
    import bitsandbytes as bnb

    from fresque.quantize import SKIP, _to_nf4

    _to_nf4(module, "meta", skip=SKIP if skip is None else skip)
    rest = dict(state)
    for name, layer in module.named_modules():
        if not isinstance(layer, bnb.nn.Linear4bit):
            continue
        key = f"{name}.weight"
        stats = {k[len(key) + 1:]: rest.pop(k) for k in list(rest) if k.startswith(key + ".")}
        layer.weight = bnb.nn.Params4bit.from_prequantized(rest.pop(key), stats, device="cpu")
    return rest

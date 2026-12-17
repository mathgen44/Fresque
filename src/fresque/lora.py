"""LoRA pour FLUX.2 Klein et FLUX 3 Image Klein : catalogue, lecture et application au
transformer.

Les fichiers se déposent dans `models/loras/` (sous-dossiers permis), comme dans
ComfyUI. FLUX.2 : formats reconnus par diffusers, ComfyUI / ai-toolkit
(`diffusion_model.`), kohya (`lora_unet_`), PEFT / diffusers (`transformer.`).
FLUX 3 : noms d'origine de BFL (`diffusion_model.content_mode_blocks…`, ComfyUI,
ai-toolkit) ou de diffusers (`transformer.mode_blocks…`). Les LoKr ne sont pas pris en
charge.

Application : un crochet sur chaque couche linéaire visée ajoute
`force × échelle × B(A(x))` à sa sortie. Les poids du modèle ne sont pas modifiés :
cela fonctionne quel que soit leur format (BF16, INT8, FP8 natif, NF4), sans
rechargement, et changer de LoRA ou de force ne coûte que le transfert de ses
matrices (quelques dizaines de Mo).

La lecture des en-têtes (catalogue) ne dépend pas de PyTorch.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from fresque import catalog as cat

log = logging.getLogger("fresque.lora")

LORA_DIRS = ("loras",)
# Largeur du transformer (dimension des jetons) → modèle de base.
BASES = {3072: "FLUX.2 Klein 4B", 4096: "FLUX.2 Klein 9B"}
FLUX3_BASE = "FLUX 3 Image Klein"
# Blocs propres au transformer de FLUX 3 (noms d'origine et noms diffusers).
FLUX3_MARKERS = ("content_mode_blocks.", "txt_mode_blocks.", "mode_blocks.")


def family_of_keys(keys) -> str:
    """« flux3 » si les clés visent des blocs de FLUX 3, « flux2 » sinon."""
    return "flux3" if any(m in k for k in keys for m in FLUX3_MARKERS) else "flux2"


class LoraError(ValueError):
    """LoRA illisible ou incompatible avec le modèle : inutile de réessayer ailleurs."""


# --- Catalogue ------------------------------------------------------------------------


@dataclass(frozen=True)
class LoraFile:
    name: str  # chemin relatif au dossier loras/, comme dans ComfyUI
    path: Path
    base: str | None  # modèle de base déduit des dimensions, si reconnu
    rank: int | None
    problem: str | None = None  # raison pour laquelle le fichier est ignoré
    family: str = "flux2"  # « flux2 » ou « flux3 » : modèles auxquels il s'applique


def _inspect(path: Path) -> tuple[str | None, int | None, str | None, str]:
    """(base, rang, problème, famille) d'après l'en-tête safetensors, sans lire les
    poids."""
    try:
        header = cat.read_header(path)
    except (OSError, ValueError) as exc:
        return None, None, f"illisible : {exc}", "flux2"
    keys = list(header)
    if any(".lokr_" in k for k in keys):
        return None, None, "LoKr non pris en charge", "flux2"
    downs = [(k, v) for k, v in header.items()
             if k.endswith((".lora_A.weight", ".lora_down.weight")) and "shape" in v]
    if not downs:
        return None, None, "pas un LoRA (aucune matrice lora_A / lora_down)", "flux2"
    rank = int(downs[0][1]["shape"][0])
    if family_of_keys(keys) == "flux3":
        return FLUX3_BASE, rank, None, "flux3"
    # Largeur du modèle : entrée d'une projection d'attention (q, k, v, qkv).
    for key, info in downs:
        if any(part in key for part in ("to_q.", "to_k.", "qkv", "to_qkv_mlp_proj")):
            width = int(info["shape"][1])
            return BASES.get(width, f"inconnu (largeur {width})"), rank, None, "flux2"
    return None, rank, None, "flux2"


def scan(roots: list[Path]) -> dict[str, LoraFile]:
    """LoRA présents dans les dossiers `loras/` de chaque racine de modèles."""
    found: dict[str, LoraFile] = {}
    for root in roots:
        for sub in LORA_DIRS:
            directory = Path(root) / sub
            if not directory.is_dir():
                continue
            for path in sorted(directory.rglob("*.safetensors")):
                name = path.relative_to(directory).as_posix()
                if name in found:
                    continue
                base, rank, problem, family = _inspect(path)
                found[name] = LoraFile(name, path, base, rank, problem, family)
    return found


def available(roots: list[Path]) -> list[str]:
    return [n for n, f in scan(roots).items() if f.problem is None]


# --- Lecture ----------------------------------------------------------------------------


@dataclass
class LoraWeights:
    """Matrices d'un LoRA, par module du transformer (noms diffusers)."""

    name: str
    layers: dict[str, tuple[object, object, float]]  # module → (A, B, échelle)


def load(path: Path, name: str | None = None, family: str = "flux2") -> LoraWeights:
    """Matrices du LoRA pour un modèle de la famille `family` ; LoraError si le fichier
    est prévu pour l'autre famille."""
    import torch

    try:
        keys = list(cat.read_header(path))
    except (OSError, ValueError) as exc:
        raise LoraError(f"{path.name} : lecture impossible ({exc})") from exc
    found = family_of_keys(keys)
    if found != family:
        wanted, other = (("FLUX 3", "FLUX.2") if family == "flux3"
                         else ("FLUX.2", "FLUX 3"))
        raise LoraError(f"{path.name} : LoRA prévu pour {other}, inutilisable avec un "
                        f"modèle {wanted} (nœud « LoRA ({other}) » avec un modèle {other})")
    if family == "flux3":
        return _load_flux3(path, name)
    from diffusers import Flux2KleinPipeline

    try:
        state, metadata = Flux2KleinPipeline.lora_state_dict(
            str(path), return_lora_metadata=True)
    except Exception as exc:  # format inconnu, fichier abîmé…
        raise LoraError(f"{path.name} : lecture impossible ({exc})") from exc
    if any(".lokr_" in k for k in state):
        raise LoraError(f"{path.name} : LoKr non pris en charge")
    # Échelle alpha / rang : métadonnées PEFT, ou clés « .alpha » ; 1 sinon (les
    # fichiers kohya ont déjà été mis à l'échelle par la conversion).
    default_alpha = None
    if metadata:
        cfg = metadata.get("transformer", metadata) if isinstance(metadata, dict) else {}
        default_alpha = cfg.get("lora_alpha") if isinstance(cfg, dict) else None
    layers: dict[str, tuple[object, object, float]] = {}
    skipped = 0
    for key, a in state.items():
        if not key.endswith(".lora_A.weight"):
            continue
        module = key[: -len(".lora_A.weight")]
        if not module.startswith("transformer."):
            skipped += 1  # encodeur de texte : non pris en charge
            continue
        b = state.get(f"{module}.lora_B.weight")
        if b is None:
            continue
        rank = a.shape[0]
        alpha = state.get(f"{module}.alpha")
        alpha = float(alpha) if alpha is not None else default_alpha
        scale = float(alpha) / rank if alpha else 1.0
        layers[module[len("transformer."):]] = (
            a.to(torch.bfloat16).contiguous(), b.to(torch.bfloat16).contiguous(), scale)
    if skipped:
        log.warning("%s : %d couches hors transformer ignorées", path.name, skipped)
    if not layers:
        raise LoraError(f"{path.name} : aucune couche du transformer")
    return LoraWeights(name or path.name, layers)


def flux3_module_names(modules: list[str]) -> dict[str, str]:
    """Noms d'origine (BFL / ComfyUI) des couches de FLUX 3 → noms diffusers."""
    from diffusers.loaders.single_file_utils import (
        convert_flux3_transformer_checkpoint_to_diffusers,
    )

    out = {}
    for module in modules:
        converted = convert_flux3_transformer_checkpoint_to_diffusers(
            {f"{module}.weight": None})
        if converted:
            out[module] = next(iter(converted)).removesuffix(".weight")
    return out


def _load_flux3(path: Path, name: str | None) -> LoraWeights:
    import torch
    from safetensors.torch import load_file

    try:
        state = load_file(str(path))
    except Exception as exc:
        raise LoraError(f"{path.name} : lecture impossible ({exc})") from exc
    # Formats kohya : lora_down / lora_up ; les autres : lora_A / lora_B.
    pairs: dict[str, tuple] = {}
    for key, a in state.items():
        for down, up in ((".lora_A.weight", ".lora_B.weight"),
                         (".lora_down.weight", ".lora_up.weight")):
            if key.endswith(down):
                module = key[: -len(down)]
                b = state.get(module + up)
                if b is not None:
                    pairs[module] = (a, b, state.get(f"{module}.alpha"))
    skipped = 0
    original: dict[str, tuple[object, object, float]] = {}
    for module, (a, b, alpha) in pairs.items():
        for prefix in ("diffusion_model.", "transformer.", "model.diffusion_model."):
            if module.startswith(prefix):
                inner = module[len(prefix):]
                break
        else:
            skipped += 1  # encodeur de texte ou format inconnu
            continue
        rank = a.shape[0]
        scale = float(alpha) / rank if alpha is not None else 1.0
        a = a.to(torch.bfloat16).contiguous()
        b = b.to(torch.bfloat16).contiguous()
        if inner.endswith(".qkv"):
            # QKV fusionnés (ComfyUI) : une même matrice A, B en trois parts.
            stem = inner.removesuffix("qkv")
            for part, chunk in zip(("q_proj", "k_proj", "v_proj"),
                                   torch.chunk(b, 3, dim=0), strict=True):
                original[stem + part] = (a, chunk.contiguous(), scale)
        else:
            original[inner] = (a, b, scale)
    if any(m.startswith(("mode_blocks.", "single_transformer_blocks."))
           or ".attn.to_" in m for m in original):
        layers = original  # déjà aux noms diffusers
    else:
        names = flux3_module_names(list(original))
        layers = {names.get(m, m): v for m, v in original.items()}
    if skipped:
        log.warning("%s : %d couches hors transformer ignorées", path.name, skipped)
    if not layers:
        raise LoraError(f"{path.name} : aucune couche du transformer")
    return LoraWeights(name or path.name, layers)


# --- Application ------------------------------------------------------------------------


class LoraManager:
    """Applique une liste de LoRA (avec leur force) au transformer, par crochets.

    `apply([(chemin, force), …])` ne refait rien si la liste n'a pas changé ; une liste
    vide retire tous les crochets (le modèle redevient exactement celui d'origine)."""

    def __init__(self, transformer, max_cached: int = 4, family: str = "flux2"):
        self.transformer = transformer
        self.family = family
        self._modules = dict(transformer.named_modules())
        self._cache: OrderedDict[Path, LoraWeights] = OrderedDict()
        self.max_cached = max_cached
        self._handles: list = []
        self._active: tuple = ()

    def _weights(self, path: Path) -> LoraWeights:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        weights = load(path, family=self.family)
        self._check(weights)
        self._cache[path] = weights
        while len(self._cache) > self.max_cached:
            self._cache.popitem(last=False)
        return weights

    def _check(self, weights: LoraWeights) -> None:
        missing, wrong = [], []
        for module, (a, b, _) in weights.layers.items():
            target = self._modules.get(module)
            if target is None or not hasattr(target, "in_features"):
                missing.append(module)
            elif a.shape[1] != target.in_features or b.shape[0] != target.out_features:
                wrong.append(module)
        if wrong or len(missing) == len(weights.layers):
            raise LoraError(
                f"{weights.name} : incompatible avec ce modèle "
                f"({len(wrong) or len(missing)} couches de dimensions différentes ; "
                f"LoRA prévu pour un autre modèle de base ?)")
        if missing:
            log.warning("%s : %d couches inconnues ignorées (ex. %s)", weights.name,
                        len(missing), missing[0])

    def memory(self) -> list[dict]:
        """LoRA en mémoire : copies en RAM (cache), et copies sur le GPU des LoRA actifs."""
        from fresque.metrics import memory_item, tensors_memory

        device, active = self._active or (None, ())
        strengths = {p: s for p, s in active}
        items = []
        for path, weights in self._cache.items():
            tensors = [t for a, b, _ in weights.layers.values() for t in (a, b)]
            sizes = tensors_memory(tensors)
            if path in strengths and device is not None and device.type == "cuda":
                sizes["vram"] = sizes["ram"]  # copie sur le GPU, pour les crochets
            detail = (f"actif ×{strengths[path]:g}".replace(".", ",") if path in strengths
                      else "en cache")
            items.append(memory_item(path.stem, "lora", detail, sizes))
        return items

    def clear(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._active = ()

    def apply(self, loras: list[tuple[Path, float]]) -> None:
        import torch

        wanted = tuple((Path(p), float(s)) for p, s in loras if float(s) != 0.0)
        # Le transformer peut changer de place (résidence VRAM) : à réappliquer.
        device = next(self.transformer.parameters()).device
        if device.type == "meta":
            # Chargement par blocs (VRAM insuffisante) : les poids du transformer sont
            # chargés à la volée ; le LoRA reste en RAM et suit chaque bloc (crochet).
            device = torch.device("cpu")
        if (device, wanted) == self._active or (not wanted and not self._active):
            return
        self.clear()
        if not wanted:
            return
        per_module: dict[str, list] = {}
        for path, strength in wanted:
            for module, (a, b, scale) in self._weights(path).layers.items():
                if module in self._modules:
                    per_module.setdefault(module, []).append(
                        (a.to(device), b.to(device), strength * scale))

        def hook(_module, inputs, output, terms):
            x = inputs[0]
            extra = None
            for a, b, factor in terms:
                if a.device != x.device:  # chargement par blocs : rare et lent
                    a, b = a.to(x.device), b.to(x.device)
                delta = torch.nn.functional.linear(
                    torch.nn.functional.linear(x.to(a.dtype), a), b) * factor
                extra = delta if extra is None else extra + delta
            return output + extra.to(output.dtype)

        for module, terms in per_module.items():
            target = self._modules[module]
            self._handles.append(target.register_forward_hook(
                lambda m, i, o, terms=terms: hook(m, i, o, terms)))
        self._active = (device, wanted)
        log.info("LoRA actifs : %s (%d couches)",
                 ", ".join(f"{p.name}×{s:g}" for p, s in wanted), len(per_module))

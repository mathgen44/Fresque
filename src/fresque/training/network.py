"""Réseau LoRA entraînable sur le transformer de FLUX 3 (gelé, éventuellement quantifié).

Comme à l'inférence (`fresque.lora`), un crochet sur chaque couche linéaire visée
ajoute `échelle × B(A(x))` à sa sortie : les poids du modèle ne sont jamais modifiés,
ce qui marche aussi sur un transformer en INT8 (le gradient traverse la couche gelée
vers son entrée). A suit l'initialisation de Kaiming, B part de zéro : au premier pas,
le modèle est exactement celui d'origine.

Couches visées : attention (q, k, v, sortie) et MLP (entrée, sortie) des blocs par mode
de l'image et du texte et des blocs communs. Les blocs des images de référence
(`image_cond`) ne voient rien en texte → image : ils sont laissés de côté.

Enregistrement au format d'ai-toolkit / ComfyUI : noms d'origine de BFL préfixés par
`diffusion_model.`, matrices `lora_A` / `lora_B` en BF16 et `alpha` par couche ; Fresque
et ComfyUI le lisent tels quels.
"""

from __future__ import annotations

import math
import re

TARGET = re.compile(
    r"^(?:mode_blocks\.image\.\d+|txt_mode_blocks\.\d+|single_transformer_blocks\.\d+)"
    r"\.(?:attn\.to_q|attn\.to_k|attn\.to_v|attn\.to_out\.0|ff\.linear_in|ff\.linear_out)$")

_PREFIXES = (("mode_blocks.", "content_mode_blocks."),
             ("txt_mode_blocks.", "txt_mode_blocks."),
             ("single_transformer_blocks.", "single_blocks."))
_LAYERS = (("attn.to_q", "q_proj"), ("attn.to_k", "k_proj"), ("attn.to_v", "v_proj"),
           ("attn.to_out.0", "attn_out"), ("ff.linear_in", "mlp_in"),
           ("ff.linear_out", "mlp_out"))
SAVE_PREFIX = "diffusion_model."


def bfl_name(module: str) -> str:
    """Nom diffusers d'une couche visée → nom d'origine de BFL (sans préfixe)."""
    for old, new in _PREFIXES:
        if module.startswith(old):
            rest = module[len(old):]
            for d, b in _LAYERS:
                if rest.endswith("." + d):
                    return new + rest[: -len(d)] + b
    raise ValueError(f"couche non visée : {module}")


def diffusers_name(original: str) -> str:
    """Inverse de `bfl_name`."""
    for old, new in _PREFIXES:
        if original.startswith(new):
            rest = original[len(new):]
            for d, b in _LAYERS:
                if rest.endswith("." + b):
                    return old + rest[: -len(b)] + d
    raise ValueError(f"couche inconnue : {original}")


def target_modules(transformer) -> dict:
    return {n: m for n, m in transformer.named_modules()
            if TARGET.match(n) and hasattr(m, "in_features")}


class LoraNetwork:
    """Matrices A et B (FP32, entraînables) d'une couche à l'autre ; `attach()` pose
    les crochets, `detach()` les retire."""

    def __init__(self, transformer, rank: int, alpha: float | None = None,
                 device="cuda", seed: int = 0):
        import torch

        self.rank, self.alpha = int(rank), float(alpha if alpha is not None else rank)
        self.scale = self.alpha / self.rank
        self.modules = target_modules(transformer)
        if not self.modules:
            raise ValueError("aucune couche à entraîner (transformer FLUX 3 attendu)")
        generator = torch.Generator("cpu").manual_seed(seed)
        self.params: dict[str, tuple] = {}
        for name, module in self.modules.items():
            a = torch.empty(self.rank, module.in_features)
            # kaiming_uniform_(a=√5), comme nn.Linear et PEFT
            bound = 1 / math.sqrt(module.in_features)
            a.uniform_(-bound, bound, generator=generator)
            b = torch.zeros(module.out_features, self.rank)
            self.params[name] = (a.to(device).requires_grad_(True),
                                 b.to(device).requires_grad_(True))
        self._handles: list = []
        self.enabled = True

    def parameters(self) -> list:
        return [t for pair in self.params.values() for t in pair]

    def numel(self) -> int:
        return sum(t.numel() for t in self.parameters())

    def attach(self) -> None:
        import torch.nn.functional as F

        self.detach()

        def hook(_module, inputs, output, a, b):
            if not self.enabled:
                return output
            x = inputs[0]
            delta = F.linear(F.linear(x.to(output.dtype), a.to(output.dtype)),
                             b.to(output.dtype))
            return output + delta * self.scale

        for name, module in self.modules.items():
            a, b = self.params[name]
            self._handles.append(module.register_forward_hook(
                lambda m, i, o, a=a, b=b: hook(m, i, o, a, b)))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    # --- Enregistrement --------------------------------------------------------

    def state_dict(self) -> dict:
        """Clés de BFL (`diffusion_model.…lora_A.weight`), en BF16, avec `alpha`."""
        import torch

        out = {}
        for name, (a, b) in self.params.items():
            key = SAVE_PREFIX + bfl_name(name)
            out[f"{key}.lora_A.weight"] = a.detach().to("cpu", torch.bfloat16).contiguous()
            out[f"{key}.lora_B.weight"] = b.detach().to("cpu", torch.bfloat16).contiguous()
            out[f"{key}.alpha"] = torch.tensor(self.alpha, dtype=torch.bfloat16)
        return out

    def save(self, path, metadata: dict[str, str] | None = None) -> None:
        import os

        from safetensors.torch import save_file

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        save_file(self.state_dict(), str(tmp), metadata=metadata or {})
        os.replace(tmp, path)

    def raw_state(self) -> dict:
        """Matrices FP32 aux noms diffusers (sauvegarde de reprise)."""
        return {f"{n}.{k}": t.detach().cpu() for n, (a, b) in self.params.items()
                for k, t in (("A", a), ("B", b))}

    def load_raw_state(self, state: dict) -> None:
        import torch

        with torch.no_grad():
            for name, (a, b) in self.params.items():
                a.copy_(state[f"{name}.A"])
                b.copy_(state[f"{name}.B"])

"""Application d'un format de quantification à un module PyTorch.

La quantification se fait couche par couche sur le GPU (rapide), à partir d'un
module resté en RAM : le module complet en BF16 n'a jamais besoin de tenir en VRAM.
Les modules quantifiés peuvent ensuite aller et venir entre RAM et VRAM.
"""

from __future__ import annotations

# Couches jamais quantifiées : la tête de langage de l'encodeur de texte ne sert pas
# à l'encodage (seuls les états cachés sont utilisés).
SKIP = ("lm_head",)


def _skipped(fqn: str, skip: tuple[str, ...] = SKIP) -> bool:
    return any(part in fqn for part in skip)


def quantize_module(module, fmt: str, device: str = "cuda",
                    skip: tuple[str, ...] = SKIP) -> None:
    """Quantifie en place les couches linéaires de `module`, puis le place sur `device`.
    `skip` : morceaux de noms des couches laissées en BF16."""
    from torch import nn

    if fmt == "bf16":
        module.to(device)
        return
    if fmt == "nf4":
        _to_nf4(module, device, skip=skip)
    else:
        import torchao.quantization as q

        config = {
            "int8wo": lambda: q.Int8WeightOnlyConfig(),
            # Granularité par tenseur : la mise à l'échelle par ligne n'est pas
            # disponible sur les GPU grand public Blackwell (sm_120).
            "fp8dyn": lambda: q.Float8DynamicActivationFloat8WeightConfig(
                granularity=q.PerTensor()
            ),
        }[fmt]()
        q.quantize_(
            module,
            config,
            filter_fn=lambda m, fqn: isinstance(m, nn.Linear) and not _skipped(fqn, skip),
            device=device,
        )
    module.to(device)  # couches non linéaires (normes, embeddings)


def _to_nf4(module, device: str, prefix: str = "", skip: tuple[str, ...] = SKIP) -> None:
    import bitsandbytes as bnb
    import torch
    from torch import nn

    for name, child in module.named_children():
        fqn = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear) and not _skipped(fqn, skip):
            layer = bnb.nn.Linear4bit(
                child.in_features, child.out_features, bias=child.bias is not None,
                compute_dtype=torch.bfloat16, quant_type="nf4",
            )
            layer.weight = bnb.nn.Params4bit(
                child.weight.data, requires_grad=False, quant_type="nf4"
            )
            if child.bias is not None:
                layer.bias = nn.Parameter(child.bias.data, requires_grad=False)
            setattr(module, name, layer.to(device))
        else:
            _to_nf4(child, device, fqn, skip)

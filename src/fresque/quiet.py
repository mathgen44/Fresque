"""Messages sans conséquence des bibliothèques, masqués au démarrage.

Ils inquiètent à la lecture du journal mais ne signalent aucun problème pour Fresque :

- « triton not found » (torch) et « Detected no triton » (torchao) : Triton n'existe pas
  sous Windows ; les noyaux utilisés par Fresque n'en ont pas besoin ;
- « register_constant() on Enum subclasses is deprecated » (torch 2.15) : appel fait
  par torchao à l'import, sans effet ;
- « Unable to import `torchao` Tensor objects » (diffusers) : diffusers cherche des
  classes retirées de torchao 0.18, qui ne servent qu'à relire des modèles enregistrés
  quantifiés par torchao ; le cache de Fresque ne les utilise pas ;
- « The config attributes {'force_upcast': True} were passed to AutoencoderKLFlux2 » :
  option du fichier de configuration du VAE que diffusers ignore.

Seuls ces messages précis sont masqués : tout autre avertissement des mêmes modules
reste affiché.
"""

from __future__ import annotations

import logging

# logger → fragments de message masqués
HIDDEN = {
    "torch.utils.flop_counter": ("triton not found",),
    "torch.utils._pytree": ("is an Enum subclass",),
    "torchao.kernel.intmm": ("Detected no triton",),
    "diffusers.quantizers.torchao.torchao_quantizer": ("Unable to import `torchao` Tensor",),
    "diffusers.configuration_utils": ("{'force_upcast': True} were passed to",),
}


class _Hide(logging.Filter):
    def __init__(self, fragments: tuple[str, ...]):
        super().__init__()
        self.fragments = fragments

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        return not any(f in msg for f in self.fragments)


def install() -> None:
    """À appeler avant d'importer torch (les messages sont émis à l'import)."""
    for name, fragments in HIDDEN.items():
        logger = logging.getLogger(name)
        if not any(isinstance(f, _Hide) for f in logger.filters):
            logger.addFilter(_Hide(fragments))

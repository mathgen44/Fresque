"""Nœuds de l'éditeur graphique, déclarés en Python.

Chaque nœud est une fonction décorée par `@node` : ses entrées et sorties sont
typées, ses widgets (paramètres réglables dans l'éditeur) sont décrits, et le
schéma de l'ensemble est exporté vers l'interface (`GET /v1/nodes`).

Les fonctions ne calculent rien : elles construisent une *description* symbolique
(modèle, conditionnement, latents, image). La compilation d'un workflow transforme
ensuite chaque chemin qui aboutit à « Enregistrer l'image » en jobs pour le
coordinateur, dont les étapes lourdes (encode, denoise, decode) sont réparties
entre les workers.

Ce module ne dépend pas de PyTorch.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fresque.protocol import GenerateRequest, StepKind

# --- Types des connexions ---------------------------------------------------------

MODEL = "MODEL"
CONDITIONING = "CONDITIONING"
LATENT = "LATENT"
IMAGE = "IMAGE"

TYPE_COLORS = {MODEL: "#b39ddb", CONDITIONING: "#ffcc80", LATENT: "#f48fb1", IMAGE: "#80cbc4"}


# --- Widgets ------------------------------------------------------------------------


@dataclass(frozen=True)
class Widget:
    name: str
    kind: str  # text | int | float | combo | toggle
    label: str
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: tuple[str, ...] = ()
    multiline: bool = False
    dynamic_options: str | None = None  # ex. "models" : liste fournie à l'exécution
    # Case à cocher : quand elle est cochée, l'éditeur tire une nouvelle valeur pour
    # ce widget à chaque lancement (la valeur tirée reste affichée, donc reproductible).
    randomizes: str | None = None

    def coerce(self, value: Any) -> Any:
        """Valide et convertit une valeur venue de l'éditeur."""
        if value is None:
            value = self.default
        if self.kind == "int":
            value = int(value)
        elif self.kind == "float":
            value = float(value)
        elif self.kind == "toggle":
            value = bool(value)
        else:
            value = str(value)
        if self.kind in ("int", "float"):
            if self.min is not None and value < self.min:
                raise ValueError(f"{self.label} : minimum {self.min}")
            if self.max is not None and value > self.max:
                raise ValueError(f"{self.label} : maximum {self.max}")
        if self.kind == "combo" and self.options and value not in self.options \
                and not self.dynamic_options:
            raise ValueError(f"{self.label} : valeur inconnue « {value} »")
        return value


def Text(name, label, default="", multiline=False):  # noqa: N802
    return Widget(name, "text", label, default, multiline=multiline)


def Int(name, label, default, min=None, max=None, step=1):  # noqa: N802, A002
    return Widget(name, "int", label, default, min, max, step)


def Float(name, label, default, min=None, max=None, step=0.1):  # noqa: N802, A002
    return Widget(name, "float", label, default, min, max, step)


def Toggle(name, label, default=False, randomizes=None):  # noqa: N802
    return Widget(name, "toggle", label, default, randomizes=randomizes)


def Combo(name, label, default, options=(), dynamic_options=None):  # noqa: N802
    return Widget(name, "combo", label, default, options=tuple(options),
                  dynamic_options=dynamic_options)


# --- Déclaration des nœuds ----------------------------------------------------------


@dataclass(frozen=True)
class Port:
    name: str
    type: str
    label: str


@dataclass
class NodeSpec:
    type: str
    title: str
    category: str
    description: str
    inputs: list[Port]
    outputs: list[Port]
    widgets: list[Widget]
    step: StepKind | None
    build: Callable[..., Any]
    terminal: bool = False  # produit des résultats (point de départ de la compilation)

    def schema(self, dynamic: dict[str, list[str]]) -> dict:
        def widget(w: Widget) -> dict:
            options = list(dynamic.get(w.dynamic_options, [])) if w.dynamic_options else \
                list(w.options)
            if w.dynamic_options and w.default not in options:
                options.insert(0, w.default)
            return {
                "name": w.name, "kind": w.kind, "label": w.label, "default": w.default,
                "min": w.min, "max": w.max, "step": w.step, "options": options,
                "multiline": w.multiline, "randomizes": w.randomizes,
            }

        return {
            "type": self.type, "title": self.title, "category": self.category,
            "description": self.description, "step": self.step.value if self.step else None,
            "terminal": self.terminal,
            "inputs": [{"name": p.name, "type": p.type, "label": p.label} for p in self.inputs],
            "outputs": [{"name": p.name, "type": p.type, "label": p.label} for p in self.outputs],
            "widgets": [widget(w) for w in self.widgets],
        }


REGISTRY: dict[str, NodeSpec] = {}


def node(type_: str, *, title: str, category: str, description: str = "",
         inputs: dict[str, tuple[str, str]] | None = None,
         outputs: dict[str, tuple[str, str]] | None = None,
         widgets: list[Widget] | None = None, step: StepKind | None = None,
         terminal: bool = False):
    """Déclare un nœud. `inputs` / `outputs` : {nom: (type, libellé)}. La fonction
    décorée reçoit les entrées et les widgets par nom et renvoie un dict de sorties."""

    def register(fn):
        if type_ in REGISTRY:
            raise ValueError(f"nœud déjà déclaré : {type_}")
        REGISTRY[type_] = NodeSpec(
            type=type_, title=title, category=category, description=description,
            inputs=[Port(n, t, lbl) for n, (t, lbl) in (inputs or {}).items()],
            outputs=[Port(n, t, lbl) for n, (t, lbl) in (outputs or {}).items()],
            widgets=list(widgets or []), step=step, build=fn, terminal=terminal,
        )
        return fn

    return register


def schema(dynamic: dict[str, list[str]] | None = None) -> dict:
    dynamic = dynamic or {}
    return {
        "types": TYPE_COLORS,
        "nodes": [spec.schema(dynamic) for spec in REGISTRY.values()],
    }


# --- Valeurs symboliques -------------------------------------------------------------


@dataclass(frozen=True)
class Model:
    name: str


@dataclass(frozen=True)
class Conditioning:
    model: Model
    prompt: str
    node_id: str


@dataclass(frozen=True)
class Latent:
    conditioning: Conditioning
    width: int
    height: int
    steps: int
    guidance: float
    seed: int
    count: int
    node_id: str


@dataclass(frozen=True)
class Image:
    latent: Latent
    node_id: str


@dataclass
class Output:
    """Résultat d'un nœud terminal : les demandes de génération à lancer."""

    requests: list[GenerateRequest] = field(default_factory=list)
    # Nœud ayant produit chaque étape, pour afficher l'avancement sur le bon nœud.
    step_nodes: dict[StepKind, str] = field(default_factory=dict)
    prefix: str = ""


# --- Nœuds de base -------------------------------------------------------------------

DEFAULT_MODEL = "black-forest-labs/FLUX.2-klein-4B"


@node("LoadModel", title="Modèle", category="Modèles",
      description="Choisit le modèle utilisé par les étapes connectées.",
      outputs={"modele": (MODEL, "modèle")},
      widgets=[Combo("modele", "modèle", DEFAULT_MODEL, dynamic_options="models")])
def load_model(_id, modele):
    return {"modele": Model(modele)}


@node("EncodePrompt", title="Encodage du prompt", category="Génération",
      description="Transforme le texte en conditionnement (encodeur de texte).",
      inputs={"modele": (MODEL, "modèle")},
      outputs={"conditionnement": (CONDITIONING, "conditionnement")},
      widgets=[Text("prompt", "prompt", "une fresque murale représentant un phare sous "
                    "l'orage", multiline=True)],
      step=StepKind.ENCODE)
def encode_prompt(_id, modele: Model, prompt: str):
    if not prompt.strip():
        raise ValueError("le prompt est vide")
    return {"conditionnement": Conditioning(modele, prompt, _id)}


@node("Denoise", title="Débruitage", category="Génération",
      description="Génère les latents à partir du conditionnement.",
      inputs={"conditionnement": (CONDITIONING, "conditionnement")},
      outputs={"latent": (LATENT, "latents")},
      widgets=[
          Int("largeur", "largeur", 1024, 256, 2048, 16),
          Int("hauteur", "hauteur", 1024, 256, 2048, 16),
          Int("etapes", "étapes", 4, 1, 100),
          Float("guidage", "guidage", 1.0, 0.0, 20.0, 0.1),
          Int("graine", "graine", 0, 0, 2**31 - 1),
          Toggle("graine_aleatoire", "graine aléatoire", True, randomizes="graine"),
          Int("images", "images", 1, 1, 64),
      ],
      step=StepKind.DENOISE)
def denoise(_id, conditionnement: Conditioning, largeur, hauteur, etapes, guidage, graine,
            graine_aleatoire, images):  # graine_aleatoire : géré par l'éditeur
    if largeur % 16 or hauteur % 16:
        raise ValueError("largeur et hauteur doivent être des multiples de 16")
    return {"latent": Latent(conditionnement, largeur, hauteur, etapes, guidage, graine,
                             images, _id)}


@node("DecodeVAE", title="Décodage VAE", category="Génération",
      description="Transforme les latents en image.",
      inputs={"latent": (LATENT, "latents")}, outputs={"image": (IMAGE, "image")},
      step=StepKind.DECODE)
def decode_vae(_id, latent: Latent):
    return {"image": Image(latent, _id)}


@node("SaveImage", title="Enregistrer l'image", category="Sorties",
      description="Lance la génération et affiche le résultat.",
      inputs={"image": (IMAGE, "image")},
      widgets=[Text("prefixe", "préfixe", "fresque")], terminal=True)
def save_image(_id, image: Image, prefixe):
    lat = image.latent
    cond = lat.conditioning
    requests = [
        GenerateRequest(prompt=cond.prompt, model=cond.model.name, width=lat.width,
                        height=lat.height, steps=lat.steps, guidance=lat.guidance,
                        seed=lat.seed + i, prefix=prefixe.strip() or "fresque")
        for i in range(lat.count)
    ]
    return Output(
        requests=requests,
        step_nodes={StepKind.ENCODE: cond.node_id, StepKind.DENOISE: lat.node_id,
                    StepKind.DECODE: image.node_id},
        prefix=prefixe,
    )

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
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any

from fresque.catalog import AUTO_TEXT_ENCODER
from fresque.protocol import GenerateRequest, StepKind

# --- Types des connexions ---------------------------------------------------------

MODEL = "MODEL"
CONDITIONING = "CONDITIONING"
LATENT = "LATENT"
IMAGE = "IMAGE"
REFERENCE = "REFERENCE"  # image de référence (édition, multi-référence)
MESH = "MESH"  # modèle 3D texturé (GLB)
INT = "INT"  # nombre entier (ex. largeur et hauteur du nœud « Format d'image »)

TYPE_COLORS = {MODEL: "#b39ddb", CONDITIONING: "#ffcc80", LATENT: "#f48fb1", IMAGE: "#80cbc4",
               REFERENCE: "#a5d6a7", MESH: "#90caf9", INT: "#e0e0e0"}

# Une entrée « référence » accepte aussi une image produite (sortie d'un Décodage VAE) :
# la génération qui l'utilise attend alors cette image (passes successives).
ACCEPTS = {REFERENCE: (REFERENCE, IMAGE)}


def accepted_types(port_type: str) -> tuple[str, ...]:
    return ACCEPTS.get(port_type, (port_type,))


# Images envoyées, consultées pendant la compilation (dimensions, existence).
UPLOADS: ContextVar = ContextVar("fresque_uploads", default=None)
# Encodeurs de texte au choix par modèle, annoncés par les workers ({modèle: [noms]}),
# consultés pendant la compilation pour refuser un encodeur incompatible.
TEXT_ENCODERS: ContextVar = ContextVar("fresque_text_encoders", default=None)


# --- Widgets ------------------------------------------------------------------------


@dataclass(frozen=True)
class Widget:
    name: str
    kind: str  # text | int | float | combo | toggle | images
    label: str
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: tuple[str, ...] = ()
    multiline: bool = False
    dynamic_options: str | None = None  # ex. "models" : liste fournie à l'exécution
    # Pilote un autre widget (la graine) à chaque lancement depuis l'éditeur : case à
    # cocher (cochée : nouvelle valeur tirée), ou liste SEED_MODES. La valeur utilisée
    # reste affichée, donc reproductible.
    randomizes: str | None = None
    upload: bool = False  # liste d'images : l'éditeur ajoute un bouton d'envoi
    # Liste qui dépend de la valeur d'un autre widget du nœud (ex. encodeurs compatibles
    # avec le modèle choisi) : l'éditeur la filtre avec `choices` du schéma.
    options_by: str | None = None

    def coerce(self, value: Any) -> Any:
        """Valide et convertit une valeur venue de l'éditeur."""
        if value is None:
            value = self.default
        if self.kind == "images":  # liste d'images envoyées (identifiants)
            if isinstance(value, str):
                value = [v for v in value.splitlines() if v.strip()]
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"{self.label} : liste d'images attendue")
            return tuple(str(v).strip() for v in value if str(v).strip())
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


def Images(name, label):  # noqa: N802
    return Widget(name, "images", label, (), upload=True)


def Combo(name, label, default, options=(), dynamic_options=None, upload=False,  # noqa: N802
          randomizes=None, options_by=None):
    return Widget(name, "combo", label, default, options=tuple(options),
                  dynamic_options=dynamic_options, upload=upload, randomizes=randomizes,
                  options_by=options_by)


# Graine à chaque lancement (comme « control after generate » de ComfyUI) :
# « aléatoire » en tire une nouvelle avant le lancement, « +1 » / « -1 » lancent avec
# la graine affichée puis la changent pour le suivant, « fixe » n'y touche pas.
SEED_MODES = ("aléatoire", "+1", "-1", "fixe")


# --- Déclaration des nœuds ----------------------------------------------------------


@dataclass(frozen=True)
class Port:
    name: str
    type: str
    label: str
    optional: bool = False  # peut rester non reliée
    accepts: tuple[str, ...] = ()  # types acceptés, si différents de `accepted_types`

    @property
    def types(self) -> tuple[str, ...]:
        return self.accepts or accepted_types(self.type)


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
    # Affiche l'image sans l'enregistrer, et la laisse passer (nœud « Aperçu de l'image »).
    preview: bool = False

    def schema(self, dynamic: dict[str, list[str]]) -> dict:
        def widget(w: Widget) -> dict:
            options = list(dynamic.get(w.dynamic_options, [])) if w.dynamic_options else \
                list(w.options)
            default = w.default
            if w.dynamic_options and not default and options and not w.upload:
                default = options[0]  # ex. LoRA : le premier trouvé plutôt qu'un choix vide
            if w.dynamic_options and default not in options:
                options.insert(0, default)
            return {
                "name": w.name, "kind": w.kind, "label": w.label,
                "default": list(default) if w.kind == "images" else default,
                "min": w.min, "max": w.max, "step": w.step, "options": options,
                "multiline": w.multiline, "randomizes": w.randomizes, "upload": w.upload,
                "options_by": w.options_by, "choices": w.dynamic_options if w.options_by
                else None,
            }

        return {
            "type": self.type, "title": self.title, "category": self.category,
            "description": self.description, "step": self.step.value if self.step else None,
            "terminal": self.terminal, "preview": self.preview,
            "inputs": [{"name": p.name, "type": ",".join(p.types),
                        "label": p.label, "optional": p.optional} for p in self.inputs],
            "outputs": [{"name": p.name, "type": p.type, "label": p.label} for p in self.outputs],
            "widgets": [widget(w) for w in self.widgets],
        }


REGISTRY: dict[str, NodeSpec] = {}


def node(type_: str, *, title: str, category: str, description: str = "",
         inputs: dict[str, tuple] | None = None,
         outputs: dict[str, tuple[str, str]] | None = None,
         widgets: list[Widget] | None = None, step: StepKind | None = None,
         terminal: bool = False, preview: bool = False):
    """Déclare un nœud. `inputs` / `outputs` : {nom: (type, libellé)}, ou pour une
    entrée facultative (type, libellé, True) ; en 4e position, les types acceptés.
    La fonction décorée reçoit les entrées (None si non reliée) et les widgets par nom
    et renvoie un dict de sorties. Une entrée qui porte le nom d'un widget le remplace
    quand elle est reliée (ex. largeur venue d'un « Format d'image ») ; si la fonction
    a un paramètre `linked`, elle reçoit le nom de ces widgets reliés."""

    def register(fn):
        if type_ in REGISTRY:
            raise ValueError(f"nœud déjà déclaré : {type_}")
        REGISTRY[type_] = NodeSpec(
            type=type_, title=title, category=category, description=description,
            inputs=[Port(n, *spec) for n, spec in (inputs or {}).items()],
            outputs=[Port(n, t, lbl) for n, (t, lbl) in (outputs or {}).items()],
            widgets=list(widgets or []), step=step, build=fn,
            terminal=terminal or preview, preview=preview,
        )
        return fn

    return register


def schema(dynamic: dict[str, list[str]] | None = None,
           choices: dict[str, dict[str, list[str]]] | None = None) -> dict:
    """`choices` : pour une liste qui dépend d'un autre widget (`options_by`), ses
    valeurs selon la valeur de cet autre widget, ex. {"text_encoders": {modèle: [...]}}."""
    dynamic = dynamic or {}
    return {
        "types": TYPE_COLORS,
        "choices": choices or {},
        "nodes": [spec.schema(dynamic) for spec in REGISTRY.values()],
        "formats": {f"{name}|{size}": list(image_format(name, size))
                    for name in FORMATS for size in FORMAT_SIZES},
    }


# --- Valeurs symboliques -------------------------------------------------------------


@dataclass(frozen=True)
class Model:
    name: str
    loras: tuple[tuple[str, float], ...] = ()  # (fichier, force), dans l'ordre
    text_encoder: str | None = None  # None : choix automatique


@dataclass(frozen=True)
class Reference:
    image_id: str
    width: int
    height: int
    node_id: str
    # Lot d'images : la génération est refaite pour chaque image du lot (celle-ci est
    # la première). Vide pour une image seule.
    batch: tuple[Reference, ...] = ()
    # Image produite par une autre génération du workflow (pas encore disponible :
    # `image_id` est vide jusqu'à ce qu'elle soit terminée).
    source: Image | None = None


def as_reference(value: Any) -> Any:
    """Une image produite, reliée à une entrée « référence », devient une référence en
    attente de cette image."""
    if isinstance(value, Image):
        return Reference("", *value.size, value.node_id, source=value)
    return value


@dataclass(frozen=True)
class Conditioning:
    model: Model
    prompt: str
    node_id: str
    # Images citées par le prompt (« image 1 », « image 2 »…) : composition, essayage.
    references: tuple[Reference, ...] = ()
    identity: Identity | None = None  # visage à reprendre (nœud « Identité du visage »)
    morphology: Morphology | None = None  # corps à reprendre (nœud « Morphologie »)
    # Prompt réécrit d'abord par le « prompt upsampler » de FLUX 3 (option du nœud).
    enhance: bool = False


@dataclass(frozen=True)
class Morphology:
    """Corps de la personne, placé dans la pose voulue (carte de profondeur, image 1)."""

    node_id: str
    person: Reference
    pose: Reference | None
    strength: float
    fit: float
    draft_steps: int


@dataclass(frozen=True)
class Identity:
    """Visage de référence repris pendant le débruitage."""

    node_id: str
    reference: Reference
    strength: float
    close_up: bool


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
    references: tuple[Reference, ...] = ()
    # Taille calée sur la première référence (recalculée pour chaque image d'un lot).
    fit_reference: bool = False


@dataclass(frozen=True)
class FaceCheck:
    """Analyse des visages demandée sur l'image (avec ou sans visage de référence)."""

    node_id: str
    reference: Reference | None = None


@dataclass(frozen=True)
class FaceDetail:
    """Visage régénéré en gros plan (avec ou sans visage de référence)."""

    node_id: str
    reference: Reference | None
    steps: int
    margin: float
    prompt: str
    loras: bool
    attempts: int = 1


@dataclass(frozen=True)
class Mesh3D:
    """Modèle 3D de l'image (TRELLIS.2), après son détourage."""

    node_id: str
    seed: int
    resolution: int
    faces: int
    texture: int
    relief: bool = True
    fill_holes: bool = True
    views: tuple[str, ...] = ()  # autres vues du même objet (images envoyées)


@dataclass(frozen=True)
class Upscale:
    """Image agrandie (super-résolution, puis raffinage facultatif par le modèle)."""

    node_id: str
    factor: float
    upscaler: str  # réseau de super-résolution ; "" : celui par défaut
    refine: float  # débruitage du raffinage ; 0 : aucun
    steps: int
    prompt: str
    protect_faces: bool
    model: str | None = None  # modèle du raffinage (image chargée seulement)


@dataclass(frozen=True)
class Image:
    latent: Latent | None  # None : image chargée (`source`), pas générée
    node_id: str
    faces: FaceCheck | None = None
    background: str | None = None  # nœud qui supprime l'arrière-plan, le cas échéant
    face_detail: FaceDetail | None = None
    source: Reference | None = None  # image chargée (ou lot) traitée sans génération
    mesh: Mesh3D | None = None  # modèle 3D tiré de l'image (sortie de type MESH)
    upscale: Upscale | None = None  # image agrandie (nœud « Agrandissement »)

    @property
    def size(self) -> tuple[int, int]:
        if self.latent is None:
            return self.source.width, self.source.height
        return self.latent.width, self.latent.height


@dataclass
class Output:
    """Résultat d'un nœud terminal : les demandes de génération à lancer."""

    requests: list[GenerateRequest] = field(default_factory=list)
    # Nœud ayant produit chaque étape, pour afficher l'avancement sur le bon nœud.
    step_nodes: dict[StepKind, str] = field(default_factory=dict)
    prefix: str = ""
    batch_node: str | None = None  # « Lot d'images » en amont : avancement du lot
    image: Image | None = None  # image produite par ces demandes
    # Passe suivante : des références sont des images produites par d'autres
    # générations (`sources`). Les demandes sont alors des modèles, lancés une fois par
    # combinaison d'images de ces sources, avec chacune à sa place dans `images`
    # (`source_slots` : place → numéro de la source), et la taille de celle de la
    # place 0 si `fit_source`.
    sources: tuple[Image, ...] = ()
    source_slots: dict[int, int] = field(default_factory=dict)
    fit_source: bool = False
    # Autres champs de la demande remplis par ces images : "identity" (Identité du
    # visage), "face_reference" (Analyse des visages), "face_detail" (Détail du visage),
    # "morphology", "morphology_pose" → numéro de la source.
    source_fields: dict[str, int] = field(default_factory=dict)
    intermediate: bool = False  # étape sans « Enregistrer l'image » (passe précédente)
    preview: bool = False  # « Aperçu de l'image » : affichée, jamais enregistrée


# --- Nœuds de base -------------------------------------------------------------------

DEFAULT_MODEL = "black-forest-labs/FLUX.2-klein-4B"
MAX_REFERENCES = 4


@node("LoadModel", title="Modèle", category="Modèles",
      description="Choisit le modèle utilisé par les étapes connectées : FLUX.2 Klein "
                  "(4B, 9B) ou FLUX 3 Image Klein. Les nœuds marqués (FLUX.2) ne "
                  "fonctionnent qu'avec FLUX.2. FLUX 3 « base » : ~50 étapes, guidage "
                  "3,5 ; FLUX 3 distillé : 16 étapes, guidage 1 (édition d'une image : 4 "
                  "étapes suffisent). Encodeur de texte : « automatique » prend le plus "
                  "fidèle des encodeurs compatibles (BF16 plutôt que FP8) ; la liste ne "
                  "montre que ceux qui conviennent au modèle choisi.",
      outputs={"modele": (MODEL, "modèle")},
      widgets=[Combo("modele", "modèle", DEFAULT_MODEL, dynamic_options="models"),
               Combo("encodeur", "encodeur de texte", AUTO_TEXT_ENCODER,
                     dynamic_options="text_encoders", options_by="modele")])
def load_model(_id, modele, encodeur=AUTO_TEXT_ENCODER):
    encoder = None if encodeur in ("", AUTO_TEXT_ENCODER) else encodeur
    known = TEXT_ENCODERS.get()
    if encoder and known is not None and modele in known and encoder not in known[modele]:
        choices = ", ".join(known[modele]) or "aucun"
        raise ValueError(f"encodeur « {encoder} » incompatible avec {modele} ou absent "
                         f"(au choix : {AUTO_TEXT_ENCODER}, {choices})")
    return {"modele": Model(modele, text_encoder=encoder)}


MAX_LORAS = 8


@node("LoRA", title="LoRA (FLUX.2)", category="Modèles",
      description="Applique un LoRA FLUX.2 (dossier models/loras/) au modèle ; à enchaîner "
                  "pour en combiner plusieurs. Force négative : effet inverse. Modèles "
                  "FLUX.2 Klein seulement : pour FLUX 3, nœud « LoRA (FLUX 3) ».",
      inputs={"modele": (MODEL, "modèle")}, outputs={"modele": (MODEL, "modèle")},
      widgets=[Combo("lora", "LoRA", "", dynamic_options="loras"),
               Float("force", "force", 1.0, -4.0, 4.0, 0.05)])
def apply_lora(_id, modele: Model, lora, force):
    return _add_lora(modele, lora, force)


@node("LoRAFlux3", title="LoRA (FLUX 3)", category="Modèles",
      description="Applique un LoRA FLUX 3 (dossier models/loras/) au modèle ; à enchaîner "
                  "pour en combiner plusieurs. Force négative : effet inverse. Modèles "
                  "FLUX 3 Image Klein seulement : pour FLUX.2, nœud « LoRA (FLUX.2) ».",
      inputs={"modele": (MODEL, "modèle")}, outputs={"modele": (MODEL, "modèle")},
      widgets=[Combo("lora", "LoRA", "", dynamic_options="loras_flux3"),
               Float("force", "force", 1.0, -4.0, 4.0, 0.05)])
def apply_lora_flux3(_id, modele: Model, lora, force):
    return _add_lora(modele, lora, force)


def _add_lora(modele: Model, lora, force):
    if not lora:
        raise ValueError("aucun LoRA choisi (déposer les fichiers dans models/loras/)")
    if force == 0:
        return {"modele": modele}  # désactivé sans débrancher
    if len(modele.loras) >= MAX_LORAS:
        raise ValueError(f"au plus {MAX_LORAS} LoRA")
    return {"modele": replace(modele, loras=(*modele.loras, (lora, force)))}


@node("LoadImage", title="Charger une image", category="Entrées",
      description="Image de référence : à modifier, ou dont s'inspirer (jusqu'à 4).",
      outputs={"image": (REFERENCE, "référence")},
      widgets=[Combo("image", "image", "", dynamic_options="inputs", upload=True)])
def load_image(_id, image):
    if not image:
        raise ValueError("aucune image choisie (bouton « Envoyer » ou glisser un fichier)")
    return {"image": _reference(image, _id)}


def _reference(image_id: str, node_id: str) -> Reference:
    store = UPLOADS.get()
    if store is None:
        raise ValueError("images de référence indisponibles")
    try:
        width, height = store.size(image_id)
    except (FileNotFoundError, ValueError):
        raise ValueError(f"image introuvable : {image_id}") from None
    return Reference(image_id, width, height, node_id)


MAX_BATCH = 200


@node("ImageBatch", title="Lot d'images", category="Entrées",
      description="Plusieurs images traitées l'une après l'autre de la même façon : la "
                  "génération est refaite pour chaque image du lot (ex. retoucher une série "
                  "de photos avec la même consigne).",
      outputs={"image": (REFERENCE, "référence")},
      widgets=[Images("images", "images")])
def image_batch(_id, images):
    if not images:
        raise ValueError("le lot est vide (« Ajouter des images… » ou glisser des fichiers)")
    if len(images) > MAX_BATCH:
        raise ValueError(f"au plus {MAX_BATCH} images par lot")
    refs = tuple(_reference(i, _id) for i in dict.fromkeys(images))  # sans doublon
    first = refs[0]
    return {"image": Reference(first.image_id, first.width, first.height, _id, refs)}


def reference_size(ref: Reference) -> tuple[int, int]:
    """Taille de sortie calée sur une référence, comme le fait le pipeline : au plus
    1 mégapixel, multiple de 16."""
    w, h = ref.width, ref.height
    if w * h > 1024 * 1024:
        scale = (1024 * 1024 / (w * h)) ** 0.5
        w, h = int(w * scale), int(h * scale)
    return max(256, w // 16 * 16), max(256, h // 16 * 16)


@node("EncodePrompt", title="Encodage du prompt", category="Génération",
      description="Transforme le texte en conditionnement (encodeur de texte). « Enrichir "
                  "le prompt » : le « prompt upsampler » de FLUX 3 (pup) réécrit d'abord la "
                  "demande en une légende détaillée, en anglais, celle que FLUX 3 attend ; "
                  "avec des images de référence (édition), il les regarde pour décrire "
                  "l'image voulue. Le prompt réécrit s'affiche ici et reste dans les "
                  "métadonnées de l'image. Compter ~30 s au premier usage, puis ~10 à 20 s "
                  "par prompt (une série d'images du même prompt ne le refait pas).",
      inputs={"modele": (MODEL, "modèle")},
      outputs={"conditionnement": (CONDITIONING, "conditionnement")},
      widgets=[Text("prompt", "prompt", "une fresque murale représentant un phare sous "
                    "l'orage", multiline=True),
               Toggle("enrichir", "enrichir le prompt (FLUX 3)", False)],
      step=StepKind.ENCODE)
def encode_prompt(_id, modele: Model, prompt: str, enrichir: bool = False):
    if not prompt.strip():
        raise ValueError("le prompt est vide")
    return {"conditionnement": Conditioning(modele, prompt, _id, enhance=bool(enrichir))}


@node("Denoise", title="Débruitage", category="Génération",
      description="Génère les latents à partir du conditionnement. Largeur et hauteur "
                  "peuvent venir d'un « Format d'image » (entrées du même nom) : elles "
                  "l'emportent alors sur la taille de la référence.",
      inputs={"conditionnement": (CONDITIONING, "conditionnement"),
              **{f"reference_{i}": (REFERENCE, f"référence {i}", True) for i in range(1, 5)},
              "largeur": (INT, "largeur", True), "hauteur": (INT, "hauteur", True)},
      outputs={"latent": (LATENT, "latents")},
      widgets=[
          Int("largeur", "largeur", 1024, 256, 2048, 16),
          Int("hauteur", "hauteur", 1024, 256, 2048, 16),
          Int("etapes", "étapes", 4, 1, 100),
          Float("guidage", "guidage", 1.0, 0.0, 20.0, 0.1),
          Int("graine", "graine", 0, 0, 2**31 - 1),
          Combo("graine_mode", "graine à chaque lancement", SEED_MODES[0], SEED_MODES,
                randomizes="graine"),
          Int("images", "images", 1, 1, 64),
          Toggle("taille_reference", "taille de la référence", True),
      ],
      step=StepKind.DENOISE)
def denoise(_id, conditionnement: Conditioning, largeur, hauteur, etapes, guidage, graine,
            graine_mode, images, taille_reference, reference_1=None, reference_2=None,
            reference_3=None, reference_4=None, linked=frozenset()):
    # graine_mode : géré par l'éditeur. `linked` : largeur et hauteur reliées (Format
    # d'image), qui l'emportent sur la taille de la référence.
    # Les images citées par le prompt d'abord (leur numéro est celui du prompt).
    refs = conditionnement.references + tuple(
        r for r in (reference_1, reference_2, reference_3, reference_4) if r)
    ident = conditionnement.identity
    morph = conditionnement.morphology
    limit = MAX_REFERENCES - (1 if ident and ident.close_up else 0) - (2 if morph else 0)
    if len(refs) > limit:
        notes = [n for n, used in (("le gros plan du visage en occupe une",
                                    ident and ident.close_up),
                                   ("la carte et la photo de « Morphologie » en occupent "
                                    "deux", morph)) if used]
        raise ValueError(f"au plus {limit} autres images de référence"
                         + (f" ({' ; '.join(notes)})" if notes else ""))
    imposed = bool({"largeur", "hauteur"} & linked)  # taille venue d'un nœud relié
    fit = bool(refs and taille_reference and not imposed)
    if morph is not None:  # cadrage : celui de la photo de pose, s'il y en a une
        fit = False
        if taille_reference and not imposed and morph.pose is not None:
            largeur, hauteur = reference_size(morph.pose)
    elif fit:  # édition : même cadrage que l'image de départ
        largeur, hauteur = reference_size(refs[0])
    if largeur % 16 or hauteur % 16:
        raise ValueError("largeur et hauteur doivent être des multiples de 16")
    return {"latent": Latent(conditionnement, largeur, hauteur, etapes, guidage, graine,
                             images, _id, refs, fit)}


CLOSE_UP_PROMPT = (" Image {n} is a close-up of the same person's face: reproduce this face "
                   "exactly.")


@node("FaceIdentity", title="Identité du visage (FLUX.2)", category="Génération",
      description="Fait reprendre au plus près le visage d'une personne (photo de "
                  "référence) pendant le débruitage, quelles que soient la tenue et la "
                  "pose : un gros plan de son visage est ajouté aux références, et à "
                  "chaque étape le visage de l'image en cours est comparé au sien (SFace) "
                  "puis corrigé vers lui. Relier entre l'encodage du prompt et le "
                  "Débruitage ; ~2 s de plus par image.",
      inputs={"conditionnement": (CONDITIONING, "conditionnement"),
              "visage": (REFERENCE, "visage de référence")},
      outputs={"conditionnement": (CONDITIONING, "conditionnement")},
      widgets=[Float("force", "force du guidage", 6.0, 0.0, 20.0, 0.5),
               Toggle("gros_plan", "gros plan du visage", True)])
def face_identity(_id, conditionnement: Conditioning, visage: Reference, force, gros_plan):
    if conditionnement.identity is not None:
        raise ValueError("une seule « Identité du visage » par génération")
    return {"conditionnement": replace(conditionnement, identity=Identity(
        _id, visage, force, gros_plan))}


MORPHOLOGY_PROMPT = (" Follow the pose and body shape of the depth map of image 1. Keep the "
                    "face, identity and exact body shape of the person from image 2.")
DRAFT_PROMPT = " Keep the face and identity of the person from image 1."
MORPHOLOGY_LORA = "refcontrol_depth"  # nom (partiel) du LoRA de profondeur


def shift_images(text: str, delta: int) -> str:
    """« image 3 » → « image 2 » (delta −1) : numéros des images cités par le prompt."""
    import re

    return re.sub(r"\b([Ii]mage\s+)(\d+)",
                  lambda m: f"{m.group(1)}{max(1, int(m.group(2)) + delta)}", text)


@node("Morphology", title="Morphologie (FLUX.2)", category="Génération",
      description="Fait reprendre le corps de la personne (forme et proportions) dans "
                  "une autre pose : son corps est estimé en 3D d'après sa photo en pied "
                  "(SAM 3D Body), ajusté sur sa silhouette, placé dans la pose voulue, "
                  "puis rendu en carte de profondeur qui guide le débruitage (LoRA "
                  "« refcontrol » de profondeur, Klein 9B). La pose vient de la photo de "
                  "pose (seulement sa pose, jamais son corps) ou, sans elle, d'une "
                  "esquisse rapide du prompt. Dans le prompt, la personne est l'image 2 "
                  "(l'image 1 est la carte) ; les autres références suivent.",
      inputs={"conditionnement": (CONDITIONING, "conditionnement"),
              "personne": (REFERENCE, "personne (photo en pied)"),
              "pose": (REFERENCE, "pose (photo)", True)},
      outputs={"conditionnement": (CONDITIONING, "conditionnement")},
      widgets=[Float("force", "force du LoRA de profondeur", 1.0, 0.0, 2.0, 0.05),
               Float("ajustement", "ajustement sur la silhouette", 0.3, 0.0, 4.0, 0.1),
               Int("esquisse", "étapes de l'esquisse", 4, 1, 20)])
def morphology(_id, conditionnement: Conditioning, personne: Reference, force, ajustement,
               esquisse, pose: Reference | None = None):
    if conditionnement.morphology is not None:
        raise ValueError("une seule « Morphologie » par génération")
    return {"conditionnement": replace(conditionnement, morphology=Morphology(
        _id, personne, pose, force, ajustement, esquisse))}


@node("DecodeVAE", title="Décodage VAE", category="Génération",
      description="Transforme les latents en image.",
      inputs={"latent": (LATENT, "latents")}, outputs={"image": (IMAGE, "image")},
      step=StepKind.DECODE)
def decode_vae(_id, latent: Latent):
    return {"image": Image(latent, _id)}


# --- Format d'image ----------------------------------------------------------------------

# Dimensions pour FLUX.2 Klein : multiples de 16, au format horizontal (largeur, hauteur).
# « ~1 Mpx » est la taille d'entraînement du modèle, le meilleur compromis ; « ~0,5 Mpx »
# va environ deux fois plus vite ; « ~2 Mpx » donne plus de détails, plus lentement.
FORMAT_SIZES = ("~1 Mpx (conseillé)", "~0,5 Mpx (rapide)", "~2 Mpx (lent)")
_FORMAT_TABLE = {
    "1:1": ((1024, 1024), (768, 768), (1408, 1408)),
    "5:4": ((1120, 896), (800, 640), (1600, 1280)),
    "4:3": ((1152, 864), (832, 624), (1664, 1248)),
    "3:2": ((1248, 832), (864, 576), (1728, 1152)),
    "16:9": ((1360, 768), (960, 544), (1920, 1088)),
    "2:1": ((1440, 720), (1024, 512), (2048, 1024)),
    "21:9": ((1568, 672), (1120, 480), (2016, 864)),
}
FORMATS = ("1:1 carré",
           *(f"{r} horizontal" for r in _FORMAT_TABLE if r != "1:1"),
           *(f"{':'.join(reversed(r.split(':')))} vertical" for r in _FORMAT_TABLE
             if r != "1:1"))


def image_format(name: str, size: str) -> tuple[int, int]:
    """(largeur, hauteur) d'un format : « 16:9 horizontal », « 9:16 vertical »…"""
    ratio, orientation = name.split(" ", 1)
    if orientation == "vertical":
        ratio = ":".join(reversed(ratio.split(":")))
    w, h = _FORMAT_TABLE[ratio][FORMAT_SIZES.index(size)]
    return (h, w) if orientation == "vertical" else (w, h)


@node("ImageFormat", title="Format d'image", category="Entrées",
      description="Dimensions prêtes pour FLUX.2 Klein (multiples de 16) : carré, "
                  "horizontal ou vertical, aux proportions usuelles. Relier largeur et "
                  "hauteur aux entrées du même nom d'un Débruitage : elles l'emportent "
                  "sur ses réglages et sur la taille de la référence. ~1 Mpx : taille "
                  "conseillée ; ~0,5 Mpx : environ deux fois plus rapide ; ~2 Mpx : plus "
                  "de détails, plus lent.",
      outputs={"largeur": (INT, "largeur"), "hauteur": (INT, "hauteur")},
      widgets=[Combo("format", "format", "1:1 carré", FORMATS),
               Combo("taille", "taille", FORMAT_SIZES[0], FORMAT_SIZES)])
def image_format_node(_id, format, taille):  # noqa: A002
    largeur, hauteur = image_format(format, taille)
    return {"largeur": largeur, "hauteur": hauteur}


# --- Compositions et essayage (multi-référence) ----------------------------------------


def _subjects(refs_and_texts) -> tuple[tuple[Reference, ...], list[str]]:
    refs, lines = [], []
    for ref, text in refs_and_texts:
        if ref is None:
            continue
        refs.append(ref)
        what = text.strip() or "the main subject"
        lines.append(f"image {len(refs)}: {what}")
    return tuple(refs), lines


@node("Composition", title="Composition multi-sujets", category="Génération",
      description="Réunit dans une même scène les sujets de plusieurs images (jusqu'à 4) : "
                  "chacun est décrit puis cité par son numéro (« image 1 »…).",
      inputs={"modele": (MODEL, "modèle"),
              **{f"sujet_{i}": (REFERENCE, f"sujet {i}", i > 1) for i in range(1, 5)}},
      outputs={"conditionnement": (CONDITIONING, "conditionnement")},
      widgets=[
          Text("scene", "scène", "the two subjects sitting together on a park bench in "
               "autumn, natural light, photo", multiline=True),
          *[Text(f"description_{i}", f"sujet {i}", "") for i in range(1, 5)],
      ],
      step=StepKind.ENCODE)
def composition(_id, modele: Model, scene, description_1, description_2, description_3,
                description_4, sujet_1, sujet_2=None, sujet_3=None, sujet_4=None):
    refs, lines = _subjects([(sujet_1, description_1), (sujet_2, description_2),
                             (sujet_3, description_3), (sujet_4, description_4)])
    if not scene.strip():
        raise ValueError("décrire la scène")
    prompt = (
        f"{scene.strip().rstrip('.')}. Subjects: " + "; ".join(lines) + ". "
        "Keep each subject's identity, face, features, colors and proportions exactly as "
        "in its reference image."
    )
    return {"conditionnement": Conditioning(modele, prompt, _id, refs)}


@node("TryOn", title="Essayage virtuel", category="Génération",
      description="Habille la personne de l'image 1 en gardant son visage, sa pose et le "
                  "décor. Chaque vêtement vient d'une image (reproduit à l'identique) ou, "
                  "sans image reliée, de sa seule description. Le nœud rédige le prompt "
                  "(numéros des images, consignes de conservation) : avec un simple "
                  "Débruitage et ses références, c'est à vous de l'écrire.",
      inputs={"modele": (MODEL, "modèle"), "personne": (REFERENCE, "personne"),
              "vetement": (REFERENCE, "vêtement", True),
              "vetement_2": (REFERENCE, "2e article", True)},
      outputs={"conditionnement": (CONDITIONING, "conditionnement")},
      widgets=[
          Text("article", "vêtement", "the jacket"),
          Text("article_2", "2e article", ""),
          Text("consignes", "consignes", "", multiline=True),
      ],
      step=StepKind.ENCODE)
def try_on(_id, modele: Model, personne: Reference, article, article_2, consignes,
           vetement=None, vetement_2=None):
    refs = (personne,)
    items = []
    for ref, text, default in ((vetement, article, "the garment"),
                               (vetement_2, article_2, "the item")):
        what = text.strip()
        if ref is not None:
            refs += (ref,)
            items.append(f"{what or default} from image {len(refs)}")
        elif what:
            items.append(what)  # décrit seulement
    if not items:
        raise ValueError("relier une image de vêtement ou décrire le vêtement")
    copied = len(refs) > 1
    prompt = (
        f"The person from image 1 now wearing {' and '.join(items)}. "
        "Keep the face, identity, hairstyle, skin tone, body shape, pose, framing, lighting "
        "and background of image 1 unchanged. "
    )
    prompt += ("Reproduce the clothing from the reference images exactly: same cut, colors, "
               "pattern, fabric texture, logos and details, fitted naturally to the body "
               "with realistic folds." if copied else
               "The clothing is fitted naturally to the body with realistic folds.")
    if consignes.strip():
        prompt += " " + consignes.strip()
    return {"conditionnement": Conditioning(modele, prompt, _id, refs)}


# --- Retouche ------------------------------------------------------------------------------


@node("RemoveBackground", title="Supprimer l'arrière-plan", category="Retouche",
      description="Détoure le sujet : l'arrière-plan devient transparent (PNG). Relier la "
                  "sortie d'un Décodage VAE, ou une image chargée (ou un lot) pour la "
                  "détourer sans génération. Modèle BiRefNet, sur le processeur "
                  "(~215 Mo téléchargés au premier usage).",
      inputs={"image": (IMAGE, "image", False, (IMAGE, REFERENCE))},
      outputs={"image": (IMAGE, "image")},
      step=StepKind.MATTE)
def remove_background(_id, image):
    if isinstance(image, Reference):
        return {"image": Image(None, _id, background=_id, source=image)}
    if image.background is not None:
        raise ValueError("l'arrière-plan est déjà supprimé par un autre nœud")
    if image.faces is not None:
        raise ValueError("supprimer l'arrière-plan avant l'analyse des visages")
    return {"image": replace(image, background=_id)}


@node("FaceDetail", title="Détail du visage (FLUX.2)", category="Retouche",
      description="Régénère en gros plan le visage de l'image produite, puis le recolle à "
                  "sa place (recalé, couleurs ajustées, bord progressif) : plus de détails "
                  "et, avec un visage de référence (Charger une image), plus de "
                  "ressemblance. La pose de la référence n'importe pas : seuls ses traits "
                  "sont repris. Chaque essai est analysé (5 points du visage, "
                  "ressemblance) : les visages déformés sont écartés, le meilleur est "
                  "gardé, et l'image reste inchangée si aucun ne fait mieux. Relier la "
                  "sortie d'un Décodage VAE.",
      inputs={"image": (IMAGE, "image produite"),
              "reference": (REFERENCE, "visage de référence", True)},
      outputs={"image": (IMAGE, "image")},
      widgets=[
          Int("etapes", "étapes", 4, 1, 50),
          Int("essais", "essais", 2, 1, 8),
          Float("marge", "marge autour du visage", 2.0, 1.2, 4.0, 0.1),
          Toggle("loras", "appliquer les LoRA", False),
          Text("consignes", "consignes", "", multiline=True),
      ],
      step=StepKind.FACE)
def face_detail(_id, image: Image, etapes, essais, marge, loras, consignes,
                reference: Reference | None = None):
    if image.latent is None:
        raise ValueError("relier une image générée (sortie d'un Décodage VAE)")
    if image.face_detail is not None:
        raise ValueError("le visage est déjà retouché par un autre nœud")
    if image.upscale is not None:
        raise ValueError("placer le détail du visage avant l'agrandissement")
    if image.background is not None or image.faces is not None:
        raise ValueError("placer le détail du visage avant la suppression de l'arrière-plan "
                         "et l'analyse des visages")
    return {"image": replace(image, face_detail=FaceDetail(
        _id, reference, etapes, marge, consignes.strip(), loras, essais))}


AUTO_UPSCALER = "auto"  # réseau de super-résolution par défaut (4x-UltraSharp, sinon…)


@node("Upscale", title="Agrandissement", category="Retouche",
      description="Agrandit l'image (×1,5, ×2 ou ×4) sans la détériorer : générer en "
                  "taille moyenne (~1024 px), puis agrandir. Un réseau de super-résolution "
                  "(ESRGAN, dossier models/upscale_models/) reconstruit les détails, par "
                  "tuiles : net, fidèle, rien d'inventé. « Raffinage » (0 : aucun) : chaque "
                  "tuile repasse ensuite dans le modèle à faible débruitage pour des "
                  "textures plus naturelles (0,15 à 0,3 conseillé ; au-delà, des détails "
                  "peuvent changer) ; les visages sont alors protégés. Relier la sortie d'un "
                  "Décodage VAE, d'une retouche, ou une image chargée (ou un lot) ; le "
                  "modèle (facultatif) ne sert qu'au raffinage d'une image chargée.",
      inputs={"image": (IMAGE, "image", False, (IMAGE, REFERENCE)),
              "modele": (MODEL, "modèle (raffinage)", True)},
      outputs={"image": (IMAGE, "image")},
      widgets=[
          Combo("facteur", "facteur", "2", ("1.5", "2", "4")),
          Combo("reseau", "réseau", AUTO_UPSCALER, dynamic_options="upscalers"),
          Float("raffinage", "raffinage (débruitage)", 0.0, 0.0, 0.6, 0.05),
          Int("etapes", "étapes du raffinage", 4, 1, 20),
          Toggle("visages", "protéger les visages", True),
          Text("consignes", "consignes du raffinage", "", multiline=True),
      ],
      step=StepKind.UPSCALE)
def upscale(_id, image, facteur, reseau, raffinage, etapes, visages, consignes,
            modele: Model | None = None):
    spec = Upscale(_id, float(facteur), "" if reseau in ("", AUTO_UPSCALER) else reseau,
                   raffinage, etapes, consignes.strip(), visages,
                   modele.name if modele else None)
    if modele is not None and modele.loras:
        raise ValueError("le raffinage n'applique pas les LoRA : relier le modèle sans LoRA")
    if isinstance(image, Reference):
        if image.source is not None:
            raise ValueError("relier l'image produite directement, sans passer par une "
                             "référence")
        return {"image": Image(None, _id, source=image, upscale=spec)}
    if modele is not None:
        raise ValueError("l'image générée est raffinée par son propre modèle : ne relier "
                         "« modèle » que pour une image chargée")
    if image.upscale is not None:
        raise ValueError("l'image est déjà agrandie par un autre nœud")
    if image.background is not None or image.faces is not None or image.mesh is not None:
        raise ValueError("placer l'agrandissement avant la suppression de l'arrière-plan, "
                         "l'analyse des visages et le modèle 3D")
    return {"image": replace(image, upscale=spec)}


# --- Analyse ------------------------------------------------------------------------------


@node("FaceAnalyze", title="Analyse des visages", category="Analyse",
      description="Contrôle l'image générée : relier « image produite » à la sortie du "
                  "Décodage VAE, et la sortie à Enregistrer l'image. Compte les visages (CPU) ; "
                  "avec un visage de référence (Charger une image), "
                  "mesure la ressemblance (au-delà de 0,36 : probablement la même personne).",
      inputs={"image": (IMAGE, "image produite"),
              "reference": (REFERENCE, "visage de référence", True)},
      outputs={"image": (IMAGE, "image")},
      step=StepKind.ANALYZE)
def face_analyze(_id, image: Image, reference: Reference | None = None):
    if image.faces is not None:
        raise ValueError("l'image est déjà analysée par un autre nœud")
    return {"image": replace(image, faces=FaceCheck(_id, reference))}


def _batch_items(image: Image) -> tuple[str | None, tuple[Reference, ...]]:
    """Lot d'images en amont (au plus un) : (nœud du lot, ses images)."""
    refs = list(image.latent.references) if image.latent else [image.source]
    if image.latent and image.latent.conditioning.identity:
        refs.append(image.latent.conditioning.identity.reference)
    if image.latent and image.latent.conditioning.morphology:
        morph = image.latent.conditioning.morphology
        refs += [r for r in (morph.person, morph.pose) if r is not None]
    if image.faces and image.faces.reference:
        refs.append(image.faces.reference)
    if image.face_detail and image.face_detail.reference:
        refs.append(image.face_detail.reference)
    batches = {r.node_id: r.batch for r in refs if r.batch}
    if len(batches) > 1:
        raise ValueError("un seul « Lot d'images » par chaîne de génération")
    return next(iter(batches.items()), (None, ()))


def _extra_steps(image: Image) -> dict[StepKind, str]:
    steps = {}
    if image.face_detail is not None:
        steps[StepKind.FACE] = image.face_detail.node_id
    if image.upscale is not None:
        steps[StepKind.UPSCALE] = image.upscale.node_id
    if image.background is not None:
        steps[StepKind.MATTE] = image.background
    if image.faces is not None:
        steps[StepKind.ANALYZE] = image.faces.node_id
    if image.mesh is not None:
        steps[StepKind.MESH3D] = image.mesh.node_id
    return steps


def _mesh_spec(image: Image) -> dict | None:
    m = image.mesh
    return None if m is None else {"seed": m.seed, "resolution": m.resolution,
                                   "faces": m.faces, "texture": m.texture, "relief": m.relief,
                                   "fill_holes": m.fill_holes, "views": list(m.views)}


def _upscale_spec(image: Image) -> dict | None:
    u = image.upscale
    return None if u is None else {"factor": u.factor, "upscaler": u.upscaler,
                                   "refine": u.refine, "steps": u.steps, "prompt": u.prompt,
                                   "protect_faces": u.protect_faces}


def _loaded_image_output(image: Image, prefixe, batch_node, items, face_ref) -> Output:
    """Image chargée (ou lot), traitée sans génération : agrandissement, détourage,
    analyse, 3D."""
    if image.source.source is not None:
        raise ValueError("relier l'image produite directement, sans passer par une référence")

    def pick(ref, item):
        return item if item is not None and ref.node_id == batch_node else ref

    requests = [
        GenerateRequest(
            source_image=pick(image.source, item).image_id,
            prefix=prefixe.strip() or "fresque",
            **({"model": image.upscale.model} if image.upscale and image.upscale.model
               else {}),
            upscale=_upscale_spec(image),
            remove_background=image.background is not None, mesh3d=_mesh_spec(image),
            analyze_faces=image.faces is not None,
            face_reference=pick(face_ref, item).image_id if face_ref else None)
        for item in items or (None,)
    ]
    return Output(requests=requests, step_nodes=_extra_steps(image), prefix=prefixe,
                  batch_node=batch_node, image=image)


@node("SaveImage", title="Enregistrer l'image", category="Sorties",
      description="Lance la génération et affiche le résultat.",
      inputs={"image": (IMAGE, "image")},
      widgets=[Text("prefixe", "préfixe", "fresque")], terminal=True)
def save_image(_id, image: Image, prefixe):
    return image_output(image, prefixe)


@node("PreviewImage", title="Aperçu de l'image", category="Sorties",
      description="Affiche l'image d'une étape (sortie d'un Décodage VAE, d'une retouche…) "
                  "sans l'enregistrer dans la galerie, et la laisse passer vers la suite : "
                  "par exemple pour voir les images d'une première passe. Seul au bout "
                  "d'une chaîne, il lance la génération sans rien enregistrer.",
      inputs={"image": (IMAGE, "image")}, outputs={"image": (IMAGE, "image")},
      preview=True)
def preview_image(_id, image: Image):
    return {"image": image}


def preview_output(image: Image) -> Output:
    """Demandes qui produisent l'image d'un « Aperçu de l'image » (non enregistrée)."""
    out = image_output(image, "apercu")
    out.requests = [r.model_copy(update={"save": False}) for r in out.requests]
    out.preview = True
    return out


def image_output(image: Image, prefixe: str) -> Output:
    """Demandes de génération qui produisent `image` (ou son modèle 3D)."""
    lat = image.latent
    batch_node, items = _batch_items(image)
    face_ref = image.faces.reference if image.faces else None
    detail = image.face_detail
    detail_ref = detail.reference if detail else None
    if lat is None:
        if any(r is not None and r.source is not None for r in (face_ref, detail_ref)):
            raise ValueError("le visage de référence doit être une image chargée")
        return _loaded_image_output(image, prefixe, batch_node, items, face_ref)
    cond = lat.conditioning
    ident = cond.identity
    morph = cond.morphology
    # Images produites (passes précédentes : génération, détourage…) servant de
    # références ou de visage de référence, une même image pouvant servir à plusieurs
    # endroits. La génération attend qu'elles soient toutes prêtes.
    produced: dict[Image, int] = {}

    def source_index(ref: Reference) -> int:
        return produced.setdefault(replace(ref.source, faces=None), len(produced))

    slots = {i: source_index(r) for i, r in enumerate(lat.references) if r.source is not None}
    fields = {"identity": ident.reference if ident else None,
              "morphology": morph.person if morph else None,
              "morphology_pose": morph.pose if morph else None,
              "face_reference": face_ref, "face_detail": detail_ref}
    fields = {k: source_index(r) for k, r in fields.items()
              if r is not None and r.source is not None}
    if produced and batch_node is not None:
        raise ValueError("une image produite et un « Lot d'images » ne peuvent pas servir "
                         "de références à la même génération (relier le lot à la passe "
                         "précédente)")
    requests = []
    for item in items or (None,):
        def pick(ref, item=item):
            return item if item is not None and ref.node_id == batch_node else ref

        refs = [pick(r) for r in lat.references]
        width, height = reference_size(refs[0]) if lat.fit_reference else (lat.width,
                                                                           lat.height)
        text = cond.prompt
        morph_spec = None
        if morph is not None:
            # Image 1 : la carte, image 2 : la personne (ajoutées par le worker devant
            # les autres références).
            text = "refcontrol. " + text.rstrip() + MORPHOLOGY_PROMPT
            morph_spec = {
                "person": pick(morph.person).image_id,
                "pose": pick(morph.pose).image_id if morph.pose else None,
                "strength": morph.strength, "fit": morph.fit,
                "draft_steps": morph.draft_steps,
                "draft_prompt": shift_images(cond.prompt, -1).rstrip() + DRAFT_PROMPT}
        if ident and ident.close_up:
            text = text.rstrip() + CLOSE_UP_PROMPT.format(
                n=len(refs) + 1 + (2 if morph else 0))
        for i in range(lat.count):
            requests.append(GenerateRequest(
                prompt=text, enhance_prompt=cond.enhance,
                identity=None if ident is None else {
                    "reference": pick(ident.reference).image_id,
                    "strength": ident.strength, "close_up": ident.close_up},
                morphology=morph_spec,
                model=cond.model.name, text_encoder=cond.model.text_encoder,
                width=width, height=height,
                steps=lat.steps, guidance=lat.guidance, seed=lat.seed + i,
                prefix=prefixe.strip() or "fresque", images=[r.image_id for r in refs],
                loras=[{"name": n, "strength": f} for n, f in cond.model.loras],
                analyze_faces=image.faces is not None,
                face_reference=pick(face_ref).image_id if face_ref else None,
                remove_background=image.background is not None,
                upscale=_upscale_spec(image),
                mesh3d=_mesh_spec(image),
                face_detail=None if detail is None else {
                    "reference": pick(detail_ref).image_id if detail_ref else None,
                    "steps": detail.steps, "margin": detail.margin,
                    "prompt": detail.prompt, "loras": detail.loras,
                    "attempts": detail.attempts}))
    step_nodes = {StepKind.ENCODE: cond.node_id, StepKind.DENOISE: lat.node_id,
                  StepKind.DECODE: image.node_id, **_extra_steps(image)}
    return Output(requests=requests, step_nodes=step_nodes, prefix=prefixe,
                  batch_node=batch_node, image=image,
                  sources=tuple(produced), source_slots=slots,
                  fit_source=bool(0 in slots and lat.fit_reference),
                  source_fields=fields)


# --- 3D ----------------------------------------------------------------------------------


@node("ImageTo3D", title="Image vers 3D", category="3D",
      description="Modèle 3D texturé (GLB, matériaux PBR) tiré d'une image : relier la sortie "
                  "d'un Décodage VAE, d'une retouche, ou une image chargée (ou un lot). Le "
                  "sujet est détouré puis reconstruit par TRELLIS.2 sur le GPU (~1 min 30 à "
                  "la résolution 1024, ~2 min 45 à 1536). « Relief » : les détails fins du "
                  "maillage complet (gravures, arêtes) sont gardés dans une carte de "
                  "normales, et les creux assombris (occlusion ambiante). « Boucher les "
                  "petits trous » : les défauts du maillage sont refermés, les perçages "
                  "voulus restent ouverts. « Vue 2 » à « vue 4 » (facultatives) : autres "
                  "photos du même objet (de dos, de côté…), pour reconstruire ce que "
                  "l'image principale ne montre pas ; chaque vue ajoute du temps de calcul. "
                  "Poids à placer dans models/ (voir le README).",
      inputs={"image": (IMAGE, "image", False, (IMAGE, REFERENCE)),
              "vue2": (REFERENCE, "vue 2", True),
              "vue3": (REFERENCE, "vue 3", True),
              "vue4": (REFERENCE, "vue 4", True)},
      outputs={"modele3d": (MESH, "modèle 3D")},
      widgets=[
          Int("graine", "graine", 42, 0, 2**31 - 1),
          Combo("resolution", "résolution", "1024", ("1024", "1536")),
          Int("faces", "faces", 200_000, 10_000, 2_000_000, 10_000),
          Combo("texture", "texture", "2048", ("1024", "2048", "4096")),
          Toggle("relief", "relief (normales, occlusion)", True),
          Toggle("trous", "boucher les petits trous", True),
      ],
      step=StepKind.MESH3D)
def image_to_3d(_id, image, graine, resolution, faces, texture, relief=True, trous=True,
                vue2=None, vue3=None, vue4=None):
    views = [v for v in (vue2, vue3, vue4) if v is not None]
    for v in views:
        if v.source is not None or v.batch:
            raise ValueError("les vues supplémentaires doivent être des images chargées "
                             "une à une (« Charger une image »)")
    mesh = Mesh3D(_id, graine, int(resolution), faces, int(texture), relief, trous,
                  tuple(v.image_id for v in views))
    if isinstance(image, Reference):
        if image.source is not None:
            raise ValueError("relier l'image produite directement, sans passer par une "
                             "référence")
        return {"modele3d": Image(None, _id, source=image, mesh=mesh)}
    if image.mesh is not None:
        raise ValueError("l'image a déjà un modèle 3D")
    if image.faces is not None:
        raise ValueError("relier l'image avant l'analyse des visages")
    return {"modele3d": replace(image, mesh=mesh)}


@node("SaveModel3D", title="Enregistrer le modèle 3D", category="Sorties",
      description="Lance la reconstruction et affiche le modèle 3D (cliquer pour le faire "
                  "tourner). Le GLB est enregistré dans le dossier des images.",
      inputs={"modele3d": (MESH, "modèle 3D")},
      widgets=[Text("prefixe", "préfixe", "fresque3d")], terminal=True)
def save_model_3d(_id, modele3d: Image, prefixe):
    return image_output(modele3d, prefixe)

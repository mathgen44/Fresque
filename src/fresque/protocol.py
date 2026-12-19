"""Messages échangés entre clients, coordinateur et workers (API HTTP /v1).

Ce module ne dépend pas de PyTorch : le coordinateur peut tourner sur une machine
sans GPU (conteneur léger).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, Field, model_validator

from fresque.catalog import AUTO_TEXT_ENCODER

API_PREFIX = "/v1"
META_HEADER = "X-Fresque-Meta"  # métadonnées JSON accompagnant un résultat binaire


class StepKind(StrEnum):
    ENCODE = "encode"    # prompt → embeddings (safetensors)
    DENOISE = "denoise"  # embeddings → latents (safetensors)
    DECODE = "decode"    # latents → image (PNG)
    ANALYZE = "analyze"  # image → analyse des visages (JSON), sur CPU, facultative
    MATTE = "matte"  # image → image sans arrière-plan (PNG RGBA), sur CPU, facultative
    FACE = "face"  # image → image au visage régénéré en gros plan (modèle), facultative
    MESH3D = "mesh3d"  # image détourée → modèle 3D texturé (GLB), TRELLIS.2 sur le GPU
    # image → image agrandie (super-résolution, raffinage facultatif par le modèle)
    UPSCALE = "upscale"


STEP_ORDER = (StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE)
# Étapes qui exécutent le modèle demandé (les autres n'en dépendent pas).
MODEL_STEPS = frozenset(STEP_ORDER + (StepKind.FACE,))


def job_steps(request: GenerateRequest) -> tuple[StepKind, ...]:
    """Étapes d'une génération : encode → denoise → decode, puis le détail du visage,
    l'agrandissement, le détourage et l'analyse si demandés. Une image existante
    (`source_image`) est seulement agrandie et/ou détourée. Le modèle 3D (`mesh3d`)
    part de l'image détourée, en dernier."""
    upscale = (StepKind.UPSCALE,) if request.upscale else ()
    if request.source_image:
        matte = request.remove_background or request.mesh3d or not upscale
        steps: tuple[StepKind, ...] = upscale + ((StepKind.MATTE,) if matte else ())
    else:
        steps = STEP_ORDER + ((StepKind.FACE,) if request.face_detail else ()) + upscale
        if request.remove_background or request.mesh3d:
            steps += (StepKind.MATTE,)
    if request.mesh3d:
        return steps + (StepKind.MESH3D,)
    return steps + ((StepKind.ANALYZE,) if request.analyze_faces else ())


# Étapes qui produisent l'image du job (la dernière l'emporte).
IMAGE_STEPS = (StepKind.DECODE, StepKind.FACE, StepKind.UPSCALE, StepKind.MATTE)


def runs_model(request: GenerateRequest, kind: StepKind) -> bool:
    """L'étape exécute-t-elle le modèle de la demande ? L'agrandissement seulement
    quand il raffine l'image (sinon le réseau de super-résolution suffit)."""
    if kind == StepKind.UPSCALE:
        return request.upscale is not None and request.upscale.refine > 0
    return kind in MODEL_STEPS


def uses_text_encoder(request: GenerateRequest, kind: StepKind) -> bool:
    """L'étape encode-t-elle un prompt (il lui faut alors l'encodeur de texte demandé) ?
    Encodage, retouche du visage, raffinage de l'agrandissement, ébauche de la
    morphologie (pendant le débruitage)."""
    if kind == StepKind.DENOISE:
        return request.morphology is not None
    return kind in (StepKind.ENCODE, StepKind.FACE) or (
        kind == StepKind.UPSCALE and runs_model(request, kind))


def uses_loras(request: GenerateRequest, kind: StepKind) -> bool:
    """L'étape applique-t-elle les LoRA de la demande (il en faut alors les fichiers) ?"""
    if not request.loras:
        return False
    return kind == StepKind.DENOISE or (
        kind == StepKind.FACE and request.face_detail is not None and request.face_detail.loras)


class State(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"  # arrêté depuis l'éditeur ou l'API


def output_blob_id(task_id: str) -> str:
    """Identifiant sous lequel le coordinateur range le résultat d'une tâche : le
    worker qui l'a produit peut ainsi réutiliser sa copie locale sans la télécharger."""
    return f"{task_id}.out"


class LoraSpec(BaseModel):
    name: str = Field(min_length=1, max_length=200)  # chemin relatif au dossier loras/
    strength: float = Field(1.0, ge=-4.0, le=4.0)


class FaceDetailSpec(BaseModel):
    """Détail du visage : le visage de l'image produite régénéré en gros plan."""

    reference: str | None = None  # image envoyée : visage dont reprendre les traits
    steps: int = Field(4, ge=1, le=50)
    margin: float = Field(2.0, ge=1.2, le=4.0)  # découpe : fois la taille du visage
    prompt: str = Field("", max_length=1000)  # consignes en plus
    loras: bool = False  # appliquer aussi les LoRA du modèle
    # Essais (graines successives) : le plus ressemblant et le moins déformé est gardé.
    attempts: int = Field(1, ge=1, le=8)


class UpscaleSpec(BaseModel):
    """Agrandissement : super-résolution (ESRGAN) par tuiles, puis raffinage facultatif
    de chaque tuile par le modèle (img2img à faible débruitage)."""

    factor: float = Field(2.0)  # 1,5, 2 ou 4
    upscaler: str = Field("", max_length=200)  # réseau (fichier sans extension) ; "" : défaut
    refine: float = Field(0.0, ge=0.0, le=0.6)  # débruitage du raffinage ; 0 : aucun
    steps: int = Field(4, ge=1, le=20)  # étapes du raffinage
    prompt: str = Field("", max_length=1000)  # consignes du raffinage, en plus
    protect_faces: bool = True  # visages laissés tels que la super-résolution les rend

    @model_validator(mode="after")
    def _factor(self):
        if self.factor not in (1.5, 2.0, 4.0):
            raise ValueError("facteur d'agrandissement : 1,5, 2 ou 4")
        return self


class IdentitySpec(BaseModel):
    """Identité du visage : la personne générée reprend le visage d'une référence."""

    reference: str  # image envoyée : visage à reprendre
    strength: float = Field(6.0, ge=0.0, le=20.0)  # guidage pendant le débruitage
    close_up: bool = True  # gros plan du visage ajouté aux références (dernière image)


class MorphologySpec(BaseModel):
    """Morphologie : le corps de la personne (estimé en 3D d'après sa photo) placé dans
    la pose voulue et rendu en carte de profondeur, qui guide le débruitage (LoRA
    « refcontrol » de profondeur, carte en image 1)."""

    person: str  # image envoyée : la personne, en pied
    pose: str | None = None  # image envoyée : pose à prendre ; None : esquisse du prompt
    strength: float = Field(1.0, ge=0.0, le=2.0)  # force du LoRA de profondeur
    fit: float = Field(0.3, ge=0.0, le=4.0)  # ajustement de la forme sur la silhouette
    # Esquisse (sans photo de pose) : génération rapide du prompt, dont la pose est reprise.
    draft_steps: int = Field(4, ge=1, le=20)
    draft_prompt: str = Field("", max_length=4000)


class Mesh3DSpec(BaseModel):
    """Modèle 3D texturé (GLB) de l'image, avec TRELLIS.2."""

    seed: int = Field(42, ge=0)
    resolution: int = Field(1024)  # 1024 ou 1536 : finesse de la forme
    faces: int = Field(200_000, ge=10_000, le=2_000_000)  # faces après simplification
    texture: int = Field(2048)  # 1024, 2048 ou 4096 pixels de côté
    relief: bool = True  # carte de normales et occlusion ambiante du maillage complet
    fill_holes: bool = True  # petits trous du maillage refermés
    # Autres vues du même objet (images envoyées) : de dos, de côté…
    views: list[str] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def _choices(self):
        if self.resolution not in (1024, 1536):
            raise ValueError("résolution 3D : 1024 ou 1536")
        if self.texture not in (1024, 2048, 4096):
            raise ValueError("texture : 1024, 2048 ou 4096")
        return self


class GenerateRequest(BaseModel):
    prompt: str = ""  # obligatoire, sauf pour traiter une image existante
    # Prompt enrichi avant l'encodage par le « prompt upsampler » de FLUX 3 (pup) :
    # légende détaillée en anglais, en mode édition s'il y a des images de référence.
    enhance_prompt: bool = False
    # Prompt réécrit par le pup (rempli par Fresque après l'encodage, jamais par le
    # client) : c'est lui que le modèle a reçu ; `prompt` reste la demande d'origine.
    enhanced_prompt: str | None = Field(None, max_length=60000)
    model: str = "black-forest-labs/FLUX.2-klein-4B"
    # Encodeur de texte (fichier de text_encoders/) ; None : choix automatique, le plus
    # fidèle des encodeurs compatibles avec le modèle.
    text_encoder: str | None = Field(None, min_length=1, max_length=200)
    width: int = Field(1024, ge=256, le=2048, multiple_of=16)
    height: int = Field(1024, ge=256, le=2048, multiple_of=16)
    steps: int = Field(4, ge=1, le=100)
    guidance: float = Field(1.0, ge=0.0, le=20.0)
    seed: int = Field(0, ge=0)
    # Début du nom du fichier enregistré dans le dossier des images.
    prefix: str = Field("fresque", min_length=1, max_length=60, pattern=r"^[\w .\-]+$")
    # Images de référence (identifiants d'images envoyées) : édition, multi-référence.
    images: list[str] = Field(default_factory=list, max_length=4)
    # Analyse des visages de l'image produite ; avec `face_reference` (image envoyée),
    # ressemblance avec le visage de cette référence.
    analyze_faces: bool = False
    face_reference: str | None = None
    # LoRA appliqués au transformer pendant le débruitage, dans l'ordre.
    loras: list[LoraSpec] = Field(default_factory=list, max_length=8)
    # Visage de la personne repris pendant le débruitage (gros plan, guidage).
    identity: IdentitySpec | None = None
    # Corps de la personne dans la pose voulue (carte de profondeur, image 1).
    morphology: MorphologySpec | None = None
    # Visage régénéré en gros plan après le décodage.
    face_detail: FaceDetailSpec | None = None
    # Agrandissement de l'image produite (ou envoyée), avant son détourage.
    upscale: UpscaleSpec | None = None
    # Suppression de l'arrière-plan de l'image produite (PNG transparent).
    remove_background: bool = False
    # Modèle 3D de l'image produite (ou envoyée), après son détourage.
    mesh3d: Mesh3DSpec | None = None
    # Image envoyée à traiter telle quelle, sans génération (agrandissement, détourage,
    # modèle 3D).
    source_image: str | None = None
    # Image enregistrée dans le dossier des images (False : passe intermédiaire d'un
    # workflow, gardée seulement le temps de servir à la suivante).
    save: bool = True
    # Images intermédiaires enregistrées elles aussi (ex. avant la retouche du visage) :
    # étape qui les produit → préfixe du fichier.
    keep: dict[StepKind, Annotated[str, Field(min_length=1, max_length=60,
                                              pattern=r"^[\w .\-]+$")]] = Field(
        default_factory=dict)
    # Images intermédiaires gardées pour l'affichage seulement (« Aperçu de l'image »
    # d'une étape avant une retouche), jamais enregistrées.
    preview_steps: list[StepKind] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def _prompt_needed(self):
        if self.text_encoder == AUTO_TEXT_ENCODER:
            self.text_encoder = None
        if not self.enhance_prompt:
            self.enhanced_prompt = None
        if not self.source_image and not self.prompt:
            raise ValueError("le prompt est vide")
        if self.mesh3d and self.analyze_faces:
            raise ValueError("l'analyse des visages et le modèle 3D ne vont pas ensemble")
        return self


class TaskView(BaseModel):
    kind: StepKind
    state: State
    worker: str | None = None
    attempts: int = 0
    duration_s: float | None = None  # temps d'exécution déclaré par le worker
    progress: float | None = None  # 0 → 1 pendant l'exécution
    preview_url: str | None = None  # aperçu de l'image pendant le débruitage


class JobView(BaseModel):
    id: str
    state: State
    request: GenerateRequest
    tasks: list[TaskView]
    created_at: float
    finished_at: float | None = None
    error: str | None = None
    image_url: str | None = None
    file: str | None = None  # chemin de l'image enregistrée, relatif au dossier des images
    analysis: dict | None = None  # résultat de l'analyse des visages
    # Images intermédiaires enregistrées (`keep`) : étape → chemin du fichier.
    files: dict[StepKind, str] = Field(default_factory=dict)
    model_url: str | None = None  # modèle 3D (GLB), si demandé
    model_file: str | None = None  # chemin du GLB enregistré, relatif au dossier des images


class WorkerRegistration(BaseModel):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    roles: list[StepKind]
    model: str  # modèle actuellement chargé
    # Modèles présents sur la machine (catalogue) : chargés à la demande.
    models: list[str] = Field(default_factory=list)
    # Encodeurs de texte au choix pour chaque modèle (le premier : choix automatique).
    text_encoders: dict[str, list[str]] = Field(default_factory=dict)
    loras: list[str] = Field(default_factory=list)  # LoRA présents sur la machine
    flux3_loras: list[str] = Field(default_factory=list)  # ceux d'entre eux pour FLUX 3
    # Réseaux de super-résolution présents (nœud « Agrandissement »).
    upscalers: list[str] = Field(default_factory=list)
    switch_s: float = 30.0  # durée estimée d'un changement de modèle
    plan: str = ""  # description lisible du plan matériel
    hardware: dict = Field(default_factory=dict)
    shared: bool = False  # poste partagé (jeu, travail) : peut se mettre en pause
    # Machine du worker : deux voies d'une même machine échangent sans passer par le réseau.
    host: str = ""
    # Durée estimée de chaque étape (s), affinée par le worker au fil des exécutions.
    estimates: dict[StepKind, float] = Field(default_factory=dict)


class Heartbeat(BaseModel):
    paused: bool = False
    pause_reason: str | None = None
    estimates: dict[StepKind, float] = Field(default_factory=dict)
    model: str | None = None  # modèle chargé (après un changement)
    models: list[str] | None = None  # modèles présents (si la liste a changé)
    text_encoders: dict[str, list[str]] | None = None  # encodeurs au choix, par modèle
    loras: list[str] | None = None  # LoRA présents (si la liste a changé)
    flux3_loras: list[str] | None = None  # ceux d'entre eux pour FLUX 3
    upscalers: list[str] | None = None  # réseaux de super-résolution (si la liste a changé)
    switch_s: float | None = None
    plan: str | None = None  # plan matériel du modèle chargé (change avec le modèle)
    rescanned: int | None = None  # relecture des dossiers faite (numéro de la demande)


class HeartbeatReply(BaseModel):
    # Relecture des modèles et LoRA demandée depuis l'éditeur (numéro de la demande) :
    # le worker relit ses dossiers et renvoie aussitôt un battement de cœur.
    rescan: int | None = None
    # GPU réservé par un autre travail de Fresque (entraînement d'un LoRA…) : le worker
    # se met en pause et rend sa VRAM tant que ce champ est présent (raison affichée).
    hold: str | None = None


class MemoryItem(BaseModel):
    """Ce qui occupe la mémoire dans Fresque : composant du modèle, LoRA, cache."""

    name: str
    kind: str  # model | lora | cache
    detail: str = ""  # format (fp8dyn, int8wo…), force d'un LoRA, nombre d'éléments
    vram_mib: int = 0
    ram_mib: int = 0


class MemoryReport(BaseModel):
    model: str | None = None  # modèle chargé
    strategy: str | None = None  # gpu | offload | sequential | cpu
    items: list[MemoryItem] = Field(default_factory=list)
    torch_allocated_mib: int | None = None  # VRAM occupée par les tenseurs de Fresque
    torch_reserved_mib: int | None = None  # VRAM gardée par PyTorch (dont réserve libre)
    process_ram_mib: int | None = None  # RAM du processus Fresque
    warning: str | None = None  # VRAM insuffisante lors du dernier débruitage


class Metrics(BaseModel):
    """Charge de la machine d'un worker (toute la machine), envoyée en continu."""

    cpu: float = Field(ge=0, le=100)  # %
    ram_used_mib: int = Field(ge=0)
    ram_total_mib: int = Field(ge=0)
    gpu: float | None = Field(None, ge=0, le=100)  # %
    vram_used_mib: int | None = None
    vram_total_mib: int | None = None
    gpu_temp: float | None = None  # °C
    memory: MemoryReport | None = None  # détail de la mémoire utilisée par Fresque


class WorkerView(WorkerRegistration):
    enabled: bool = True  # désactivé : ne reçoit plus de tâches
    metrics: Metrics | None = None  # dernière mesure (absente pour une voie secondaire)
    # Historique récent [cpu %, ram %, gpu %, vram %], une mesure toutes les ~1,5 s.
    history: list[list[float | None]] = Field(default_factory=list)
    alive: bool
    paused: bool
    pause_reason: str | None
    busy_with: str | None  # identifiant de tâche en cours
    last_seen_s: float
    completed: int


class TaskAssignment(BaseModel):
    """Tâche confiée à un worker : il télécharge `input_url` (s'il y en a une)."""

    task_id: str
    job_id: str
    kind: StepKind
    request: GenerateRequest
    input_url: str | None = None
    input_blob: str | None = None  # identifiant, pour réutiliser une copie locale


class TaskFailure(BaseModel):
    error: str
    retryable: bool = True

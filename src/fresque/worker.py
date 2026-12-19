"""Worker : s'enregistre auprès du coordinateur, signale sa présence, vient chercher
des tâches pour ses rôles, les exécute et renvoie le résultat.

Le worker n'ouvre aucun port : toutes les connexions partent de lui. Un poste
partagé (jeu, travail) surveille le GPU et se met en pause, en libérant sa VRAM,
quand une autre application l'occupe.
"""

from __future__ import annotations

import contextlib
import gc
import io
import json
import logging
import sys
import threading
import time
from collections import OrderedDict
from typing import Protocol

from fresque.catalog import TextEncoderError
from fresque.protocol import (
    API_PREFIX,
    META_HEADER,
    Heartbeat,
    StepKind,
    TaskAssignment,
    TaskFailure,
    WorkerRegistration,
    output_blob_id,
    runs_model,
    uses_text_encoder,
)

log = logging.getLogger("fresque.worker")

# Étape qui n'encode aucun prompt : l'encodeur de texte chargé convient, quel qu'il soit.
KEEP_ENCODER = object()

MEMORY_EVERY_S = 5.0  # détail de la mémoire (parcours des poids du modèle)

ROLE_COMPONENTS = {
    StepKind.ENCODE: "text_encoder",
    StepKind.DENOISE: "transformer",
    StepKind.DECODE: "vae",
}


class TaskCancelled(Exception):
    """La tâche a été arrêtée depuis l'éditeur : le calcul en cours est abandonné."""


class Engine(Protocol):
    def encode(self, prompt: str, timings): ...
    def denoise(self, embeds, *, width, height, steps, guidance, seed, timings,
                progress=None, images=None): ...
    def decode(self, latents, timings): ...
    def release_vram(self) -> None: ...


# --- Sérialisation des tenseurs ------------------------------------------------------


def tensor_to_bytes(tensor, metadata: dict[str, str] | None = None) -> bytes:
    from safetensors.torch import save

    return save({"t": tensor.detach().to("cpu").contiguous()}, metadata=metadata)


def bytes_to_tensor(data: bytes):
    from safetensors.torch import load

    return load(data)["t"]


# --- Surveillance du GPU (poste partagé) ----------------------------------------------


class GpuMonitor:
    """Détecte qu'une autre application (un jeu…) occupe le GPU.

    Mesure : l'utilisation du processus le plus gourmand *autre que le worker*
    (NVML par processus) ; la mesure globale, à défaut, si le pilote ne la fournit
    pas — elle n'est alors fiable que lorsque le worker est inactif. Le bureau Windows
    et un navigateur restent chacun à quelques pour cent ; un jeu dépasse 80 %.

    Pause après `busy_samples` mesures consécutives au-dessus de `busy_pct` ; reprise
    après `idle_s` secondes sous `idle_pct`.
    """

    def __init__(self, busy_pct=50, idle_pct=20, busy_samples=3, idle_s=15.0, read=None):
        self.busy_pct, self.idle_pct = busy_pct, idle_pct
        self.busy_samples, self.idle_s = busy_samples, idle_s
        self._read = read or self._nvml_read
        self._streak = 0
        self._idle_since: float | None = None
        self._last_ts = 0
        self.per_process = read is not None  # mesure injectée (tests) : supposée fiable
        self.paused = False

    def _nvml_read(self) -> int | None:
        try:
            import os

            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            try:
                samples = pynvml.nvmlDeviceGetProcessUtilization(handle, self._last_ts)
            except pynvml.NVMLError:
                samples = None
            if samples is not None:
                self.per_process = True
                if samples:
                    self._last_ts = max(s.timeStamp for s in samples)
                me = os.getpid()
                return max((s.smUtil for s in samples if s.pid != me), default=0)
            self.per_process = False
            return pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
        except Exception:
            return None

    def sample(self, now: float) -> bool:
        """Une mesure (à chaque battement de cœur). Renvoie l'état de pause."""
        util = self._read()
        if util is None:
            return self.paused
        if not self.paused:
            self._streak = self._streak + 1 if util >= self.busy_pct else 0
            if self._streak >= self.busy_samples:
                self.paused, self._idle_since = True, None
        else:
            if util < self.idle_pct:
                self._idle_since = self._idle_since or now
                if now - self._idle_since >= self.idle_s:
                    self.paused, self._streak = False, 0
            else:
                self._idle_since = None
        return self.paused


# --- Moteur partagé entre les voies d'une machine ---------------------------------------


class EngineGate:
    """Moteur d'une machine, partagé par ses voies : le worker principal (GPU) et, si
    l'encodeur de texte tourne sur le CPU, une voie d'encodage qui prépare le prompt
    suivant pendant le débruitage.

    `use()` : une étape s'exécute (plusieurs voies à la fois) ; `exclusive()` : le
    modèle change, une fois toutes les étapes terminées. `gpu` : une seule étape à la
    fois sur le GPU — le gestionnaire de résidence n'est pas fait pour deux fils."""

    def __init__(self, engine, model: str):
        self.engine = engine
        self.model = model
        self.text_encoder: str | None = None  # encodeur demandé (None : automatique)
        self.gpu = threading.Lock()
        self._cond = threading.Condition()
        self._users = 0
        self._switching = False

    @contextlib.contextmanager
    def use(self):
        with self._cond:
            self._cond.wait_for(lambda: not self._switching)
            self._users += 1
        try:
            yield
        finally:
            with self._cond:
                self._users -= 1
                self._cond.notify_all()

    @contextlib.contextmanager
    def exclusive(self):
        with self._cond:
            self._cond.wait_for(lambda: not self._switching)
            self._switching = True
            self._cond.wait_for(lambda: self._users == 0)
        try:
            with self.gpu:  # ni libération de VRAM en cours
                yield
        finally:
            with self._cond:
                self._switching = False
                self._cond.notify_all()


def encodes_on_cpu(engine) -> bool:
    return bool(getattr(engine, "text_encoder_on_cpu", False))


# --- Worker ---------------------------------------------------------------------------


# Avancement du modèle 3D à chaque étape annoncée par TRELLIS.2 puis par l'export
# (préparation, structure, forme 512, forme fine, texture, décodage, simplification,
# dépliage UV, textures, relief, écriture), d'après les durées mesurées à 1024.
MESH3D_STAGES = (0.01, 0.04, 0.12, 0.3, 0.55, 0.78, 0.86, 0.9, 0.94, 0.96, 0.99)
# VRAM libre voulue pour TRELLIS.2, par résolution : au-dessous, le moteur de génération
# rend la sienne (sinon, sous Windows, le calcul déborde en RAM partagée : 80 s → 130 s).
MESH3D_VRAM_MIB = {1024: 9000, 1536: 12000}
MESH3D_KEEP_S = 300  # TRELLIS.2 gardé en RAM tant que des tâches 3D se suivent


def default_trellis(roots):
    """TRELLIS.2 avec les poids trouvés dans `roots` (dossiers de modèles)."""
    import torch

    from fresque.trellis2.pipeline import Trellis2, WeightFiles

    return Trellis2(WeightFiles.find(list(roots)),
                    device="cuda" if torch.cuda.is_available() else "cpu")


UPSAMPLER_KEEP_S = 600  # pup gardé en RAM entre deux enrichissements (rechargé en ~30 s)
UPSAMPLER_CACHE = 64  # prompts enrichis gardés (une série d'images ne le refait pas)
MISSING_UPSAMPLER = (
    "« enrichir le prompt » : prompt upsampler de FLUX 3 introuvable. Placer le GGUF "
    "Qwen3.5 du pup (ex. FLUX-3-Image-Klein-pup-…-Q8_0.gguf) et sa vision "
    "(mmproj-…-F16.gguf) dans models/prompt_upsamplers/ (ou text_encoders/).")


class UpsamplerError(ValueError):
    """Enrichissement du prompt impossible sur ce worker (pup absent ou incomplet)."""


def default_upsampler(roots, quant_cache_dir=None):
    """Pup trouvé dans `roots` (dossiers de modèles), quantifié en NF4 (~7 Go de VRAM
    pendant la réécriture), mis en cache dans `quant_cache_dir`."""
    import torch

    from fresque import catalog
    from fresque.pipelines.pup import PromptUpsampler

    found = catalog.scan(list(roots)).upsampler
    if found is None:
        raise UpsamplerError(MISSING_UPSAMPLER)
    return PromptUpsampler(found.path, found.vision, fmt="nf4",
                           quant_cache_dir=quant_cache_dir,
                           device="cuda" if torch.cuda.is_available() else "cpu")


UPSCALE_VRAM_MIB = 2500  # VRAM libre voulue pour la super-résolution (tuiles de 512 px)
MISSING_UPSCALER = (
    "« Agrandissement » : aucun modèle de super-résolution. Placer un modèle ESRGAN ×4 "
    "(.pth ou .safetensors, ex. RealESRGAN_x4plus.pth) dans models/upscale_models/, ou "
    "dans le dossier upscale_models/ d'un dossier de modèles supplémentaire (ComfyUI).")

MISSING_BODY_MODEL = (
    "« Morphologie » : modèle SAM 3D Body introuvable. Placer sam-3d-body-dinov3.ckpt "
    "(accès sur demande : huggingface.co/facebook/sam-3d-body-dinov3) dans models/body/, "
    "ou dans le dossier detection/ d'un dossier de modèles supplémentaire (ComfyUI).")


class Worker:
    def __init__(
        self,
        coordinator_url: str,
        registration: WorkerRegistration,
        engine: Engine,
        *,
        heartbeat_s: float = 5.0,
        lease_wait_s: float = 25.0,
        monitor: GpuMonitor | None = None,
        client=None,
        estimates_file=None,
        engine_factory=None,
        models_provider=None,
        gate: EngineGate | None = None,
        leader: Worker | None = None,
        analyzer_factory=None,
        remover_factory=None,
        body_factory=None,
        mesh3d_factory=None,
        upsampler_factory=None,
        upscalers_provider=None,
        loras_provider=None,
        sampler=None,
        metrics_s: float = 1.5,
    ):
        """`estimates_file` : durées mesurées, conservées d'un démarrage à l'autre pour
        que le coordinateur répartisse correctement dès la première tâche.

        `engine_factory(modèle)` : charge un autre modèle à la demande (sinon le worker ne
        sert que le modèle de `engine`) ; `engine_factory(modèle, text_encoder=nom)`
        avec un encodeur de texte choisi. `models_provider()` : modèles présents sur la
        machine, relu régulièrement (un fichier déposé apparaît sans redémarrage) ; liste
        de noms, ou {modèle: encodeurs de texte au choix, le premier automatique}.

        `gate`, `leader` : voie secondaire d'une machine (voir `encoder_lane`), qui
        partage le moteur et suit la pause du worker principal.

        `analyzer_factory()` : crée l'analyseur de visages (étape « analyze »), au
        premier besoin ; `remover_factory()` de même pour le détourage (« matte »),
        `body_factory()` pour l'estimation du corps (nœud « Morphologie »),
        `mesh3d_factory()` pour TRELLIS.2 (image → modèle 3D, nœud « Image vers 3D »),
        `upsampler_factory()` pour le pup de FLUX 3 (option « enrichir le prompt »).
        `upscalers_provider()` : {nom: chemin} des réseaux de super-résolution présents
        (nœud « Agrandissement »).
        `loras_provider()` : {nom: chemin} des LoRA présents, relu
        avec les modèles."""
        import httpx

        self.base = coordinator_url.rstrip("/")
        self.reg = registration
        self.gate = gate or EngineGate(engine, registration.model)
        self.leader = leader
        self.analyzer_factory = analyzer_factory or (leader.analyzer_factory if leader else None)
        self._analyzer = None
        self._sface = None  # SFace en PyTorch (guidage d'identité), créé au premier besoin
        self.remover_factory = remover_factory or (leader.remover_factory if leader else None)
        self._remover = None  # BiRefNet ; celui du leader s'il y en a un (`_background`)
        self._shared_lock = threading.Lock()
        self.body_factory = body_factory or (leader.body_factory if leader else None)
        self._body = None
        self.mesh3d_factory = mesh3d_factory or (leader.mesh3d_factory if leader else None)
        self._trellis = None  # TRELLIS.2 ; celui du leader s'il y en a un (`_mesh3d_pipe`)
        self._trellis_used = 0.0  # fin de la dernière tâche 3D (libération après un délai)
        self.upsampler_factory = upsampler_factory or (
            leader.upsampler_factory if leader else None)
        self._upsampler = None  # pup ; celui du leader s'il y en a un (`_upsampler_model`)
        self._upsampler_used = 0.0
        # Prompts déjà enrichis (prompt, références, taille) → prompt réécrit.
        self._enhanced: OrderedDict[tuple, str] = (
            leader._enhanced if leader else OrderedDict())
        self.upscalers_provider = upscalers_provider or (
            leader.upscalers_provider if leader else None)
        self._upscaler = None  # réseau de super-résolution chargé (le dernier utilisé)
        self.engine_factory = engine_factory
        self.models_provider = models_provider
        self.loras_provider = loras_provider or (leader.loras_provider if leader else None)
        self._lora_paths: dict = {}
        self._models_checked = 0.0
        self.heartbeat_s = heartbeat_s
        self.lease_wait_s = lease_wait_s
        self.monitor = monitor if registration.shared else None
        self.http = client or httpx.Client(timeout=httpx.Timeout(30.0, read=lease_wait_s + 30))
        self.estimates_file = estimates_file
        # Durées mesurées, par modèle (un 9B est bien plus lent qu'un 4B).
        self._by_model: dict[str, dict[StepKind, float]] = {}
        if estimates_file is not None and estimates_file.is_file():
            try:
                saved = json.loads(estimates_file.read_text(encoding="utf-8"))
                if saved and not isinstance(next(iter(saved.values())), dict):
                    saved = {registration.model: saved}  # ancien format : un seul modèle
                self._by_model = {m: {StepKind(k): float(v) for k, v in est.items()}
                                  for m, est in saved.items()}
            except (ValueError, OSError) as exc:
                log.warning("estimations illisibles (%s) : ignorées", exc)
        self.estimates: dict[StepKind, float] = (
            dict(registration.estimates) | self._by_model.get(registration.model, {})
        )
        # Derniers résultats, partagés entre les voies d'une même machine.
        self.local_blobs: OrderedDict[str, bytes] = (
            leader.local_blobs if leader else OrderedDict()
        )
        self._blobs_lock = leader._blobs_lock if leader else threading.Lock()
        self.executing = False
        self.paused = False
        self._held: str | None = None  # GPU réservé par le coordinateur (raison)
        self._last_exec_end = 0.0
        self._release_pending = False
        self._exec_lock = self.gate.gpu  # étape sur le GPU ↔ libération de la VRAM
        self._stop = threading.Event()
        # Charge de la machine (CPU, RAM, GPU, VRAM) : envoyée par le worker principal
        # seulement (une voie secondaire est sur la même machine).
        self.metrics_s = metrics_s
        self._sampler = sampler
        if self._sampler is None and leader is None:
            from fresque.metrics import SystemSampler

            self._sampler = SystemSampler()
        self._memory: dict | None = None
        self._memory_at = -MEMORY_EVERY_S

    @property
    def engine(self):
        return self.gate.engine

    @engine.setter
    def engine(self, value) -> None:
        self.gate.engine = value

    def encoder_lane(self, *, suffix: str = ".encodage", client=None,
                     estimates_file=None) -> Worker:
        """Voie d'encodage de cette machine : un second worker, enregistré à part, qui
        encode les prompts sur le CPU pendant que ce worker débruite sur le GPU. Elle
        prend aussi l'analyse des visages (CPU). Ce worker abandonne ces rôles."""
        cpu_roles = [r for r in (StepKind.ENCODE, StepKind.ANALYZE, StepKind.MATTE)
                     if r in self.reg.roles]
        reg = self.reg.model_copy(update={
            "name": self.reg.name + suffix, "roles": cpu_roles, "estimates": {},
        })
        lane = Worker(
            self.base, reg, None, heartbeat_s=self.heartbeat_s,
            lease_wait_s=self.lease_wait_s, client=client, estimates_file=estimates_file,
            engine_factory=self.engine_factory, models_provider=self.models_provider,
            gate=self.gate, leader=self,
        )
        self.reg.roles = [r for r in self.reg.roles if r not in cpu_roles]
        return lane

    # Communication

    def _url(self, path: str) -> str:
        return f"{self.base}{API_PREFIX}{path}"

    def _refresh_models(self, force: bool = False) -> bool:
        """Relit les modèles et LoRA présents ; renvoie True si la liste a changé."""
        now = time.monotonic()
        if not force and now - self._models_checked < 30:
            return False
        self._models_checked = now
        changed = False
        if self.models_provider is not None:
            try:
                found = self.models_provider()
                encoders = {m: list(e) for m, e in found.items()} \
                    if isinstance(found, dict) else {}
                models = sorted(set(found))
                changed = models != sorted(self.reg.models) or \
                    encoders != self.reg.text_encoders
                self.reg.models = models
                self.reg.text_encoders = encoders
            except Exception as exc:
                log.warning("modèles illisibles : %s", exc)
        if self.upscalers_provider is not None:
            try:
                upscalers = sorted(self.upscalers_provider())
                changed = changed or upscalers != sorted(self.reg.upscalers)
                self.reg.upscalers = upscalers
            except Exception as exc:
                log.warning("modèles de super-résolution illisibles : %s", exc)
        if self.loras_provider is not None:
            try:
                found = dict(self.loras_provider())
                # {nom: chemin}, ou {nom: LoraFile} (chemin et famille de modèles).
                self._lora_paths = {n: getattr(f, "path", f) for n, f in found.items()}
                loras = sorted(self._lora_paths)
                flux3 = sorted(n for n, f in found.items()
                               if getattr(f, "family", "flux2") == "flux3")
                changed = (changed or loras != sorted(self.reg.loras)
                           or flux3 != sorted(self.reg.flux3_loras))
                self.reg.loras = loras
                self.reg.flux3_loras = flux3
            except Exception as exc:
                log.warning("LoRA illisibles : %s", exc)
        return changed

    def register(self) -> None:
        self._refresh_models(force=True)
        self.reg.estimates = self.estimates
        r = self.http.post(self._url("/workers"), json=self.reg.model_dump(mode="json"))
        r.raise_for_status()
        log.info("enregistré auprès de %s (rôles : %s)", self.base, ", ".join(self.reg.roles))

    def _release_if_pending(self) -> None:
        """Libère la VRAM d'une pause demandée, si aucune tâche n'est en cours."""
        if self._release_pending and self._exec_lock.acquire(blocking=False):
            try:
                if self._release_pending and self.paused:
                    if self.engine is not None:
                        self.engine.release_vram()
                    if self._held:
                        self._free_for_hold()
                    log.info("VRAM libérée pour %s", self._held or "l'autre application")
                self._release_pending = False
            finally:
                self._exec_lock.release()

    def heartbeat(self, rescanned: int | None = None) -> None:
        """`rescanned` : numéro de la demande de relecture traitée (dossiers relus)."""
        self._sync_model()
        if self.leader is not None:
            self.paused = self.leader.paused  # même machine : même pause
        elif self.monitor:
            # Mesure globale (pilote sans détail par processus) : elle inclut notre propre
            # calcul, donc seulement au repos, et pas juste après une tâche.
            settled = time.monotonic() - self._last_exec_end > 5.0
            if self.monitor.per_process or (not self.executing and settled):
                was = self.paused
                self.paused = self.monitor.sample(time.monotonic())
                if self.paused and not was:
                    log.info("GPU occupé par une autre application : pause")
                    self._release_pending = True
                elif was and not self.paused:
                    log.info("GPU de nouveau libre : reprise")
                    self._release_pending = False
        if self._held:
            self.paused = True
        self._release_if_pending()
        if self.leader is None:
            self._drop_idle_trellis()
            self._drop_idle_upsampler()
        models_changed = self._refresh_models(force=rescanned is not None)
        if rescanned is not None:
            models_changed = True  # listes envoyées même inchangées : réponse à la demande
        hb = Heartbeat(
            paused=self.paused,
            pause_reason=(self._held or "GPU occupé par une autre application")
            if self.paused else None,
            estimates=self.estimates,
            model=self.reg.model,
            models=self.reg.models if models_changed else None,
            text_encoders=self.reg.text_encoders if models_changed else None,
            loras=self.reg.loras if models_changed else None,
            flux3_loras=self.reg.flux3_loras if models_changed else None,
            upscalers=self.reg.upscalers if models_changed else None,
            switch_s=self.reg.switch_s,
            plan=self.reg.plan or None,
            rescanned=rescanned,
        )
        r = self.http.post(self._url(f"/workers/{self.reg.name}/heartbeat"),
                           json=hb.model_dump(mode="json"))
        if r.status_code == 404:  # coordinateur redémarré : il ne nous connaît plus
            self.register()
            return
        r.raise_for_status()
        # Ancien coordinateur : 204 sans contenu.
        reply = r.json() if r.status_code == 200 and r.content else {}
        if isinstance(reply, dict):
            self._set_hold(reply.get("hold"))
        epoch = reply.get("rescan") if isinstance(reply, dict) else None
        if epoch is not None and rescanned is None:
            log.info("relecture des modèles et LoRA demandée depuis l'éditeur")
            self.heartbeat(rescanned=epoch)

    def memory_report(self) -> dict:
        """Ce qui occupe la VRAM et la RAM dans Fresque, sur cette machine (toutes les
        voies partagent le même moteur)."""
        from fresque.metrics import MIB, memory_item

        engine = self.gate.engine
        report = {"model": self.gate.model, "strategy": getattr(engine, "strategy", None),
                  "items": []}
        if engine is not None and hasattr(engine, "memory_report"):
            report["items"] += engine.memory_report()
            report["warning"] = getattr(engine, "vram_warning", None)
        with self._blobs_lock:
            blobs = sum(len(b) for b in self.local_blobs.values())
            count = len(self.local_blobs)
        if count:
            report["items"].append(memory_item("intermédiaires", "cache",
                                               f"{count} élément(s)", {"ram": blobs}))
        torch = sys.modules.get("torch")  # sans l'importer s'il n'est pas déjà chargé
        if torch is not None and torch.cuda.is_available():
            report["torch_allocated_mib"] = torch.cuda.memory_allocated() // MIB
            report["torch_reserved_mib"] = torch.cuda.memory_reserved() // MIB
        try:
            import psutil

            report["process_ram_mib"] = psutil.Process().memory_info().rss // MIB
        except Exception:
            pass
        return report

    def send_metrics(self) -> None:
        if self._sampler is None:
            return
        sample = self._sampler.sample()
        now = time.monotonic()
        if now - self._memory_at >= MEMORY_EVERY_S:  # parcours des poids : pas à chaque fois
            self._memory_at = now
            try:
                self._memory = self.memory_report()
            except Exception as exc:  # moteur en cours de changement…
                log.debug("détail mémoire indisponible : %s", exc)
        if self._memory is not None:
            sample["memory"] = self._memory
        r = self.http.post(self._url(f"/workers/{self.reg.name}/metrics"), json=sample)
        if r.status_code != 404:  # inconnu : le battement de cœur réenregistre
            r.raise_for_status()

    def _metrics_loop(self) -> None:
        while not self._stop.wait(self.metrics_s):
            try:
                self.send_metrics()
            except Exception as exc:
                log.debug("mesures non envoyées : %s", exc)

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.heartbeat_s):
            try:
                self.heartbeat()
            except Exception as exc:  # coordinateur indisponible : on réessaie
                log.warning("battement de cœur impossible : %s", exc)

    def lease(self) -> TaskAssignment | None:
        r = self.http.post(self._url(f"/workers/{self.reg.name}/lease"),
                           params={"wait": self.lease_wait_s})
        if r.status_code == 204:
            return None
        if r.status_code == 404:
            self.register()
            return None
        r.raise_for_status()
        return TaskAssignment.model_validate(r.json())

    def _input(self, task: TaskAssignment) -> bytes:
        with self._blobs_lock:
            data = self.local_blobs.get(task.input_blob)
        if data is not None:
            return data
        r = self.http.get(f"{self.base}{task.input_url}")
        r.raise_for_status()
        return r.content

    # Exécution

    def _sync_model(self) -> None:
        """Suit le modèle chargé par le moteur (une autre voie a pu en changer)."""
        model = self.gate.model
        if self.reg.model != model:
            if self.estimates:
                self._by_model[self.reg.model] = self.estimates
            self.estimates = dict(self._by_model.get(model, {}))
            self.reg.model = model
        plan = getattr(self.gate.engine, "plan_text", None)
        if plan:
            self.reg.plan = plan  # infobulle de la machine : plan du modèle chargé
        if self.leader is not None:
            self.reg.switch_s = self.leader.reg.switch_s

    def _needs_switch(self, model: str, text_encoder) -> bool:
        """Faut-il changer de modèle ou d'encodeur ? `text_encoder` : KEEP_ENCODER si
        l'étape n'encode aucun prompt (l'encodeur chargé convient alors)."""
        return self.gate.model != model or (
            text_encoder is not KEEP_ENCODER and self.gate.text_encoder != text_encoder)

    def _switch_model(self, model: str, text_encoder=KEEP_ENCODER) -> None:
        """Charge `model` avec l'encodeur de texte `text_encoder` (None : automatique ;
        KEEP_ENCODER : peu importe), toutes voies arrêtées. Un autre encodeur pour le
        même modèle ne recharge que l'encodeur, si le moteur le permet."""
        owner = self.leader or self
        with self.gate.exclusive():
            if not self._needs_switch(model, text_encoder):  # fait par une autre voie
                pass
            elif self.gate.model == model and hasattr(self.engine, "set_text_encoder"):
                try:
                    self.engine.set_text_encoder(text_encoder)
                    self.gate.text_encoder = text_encoder
                except NotImplementedError:
                    self._reload(model, text_encoder, owner)
            else:
                self._reload(model, text_encoder, owner)
        self._sync_model()

    def _reload(self, model: str, text_encoder, owner) -> None:
        """Décharge le moteur et charge `model` (avec `text_encoder`) ; sous exclusive()."""
        if self.engine_factory is None:
            if self.gate.model != model:
                raise RuntimeError(f"ce worker ne sert que {self.reg.model}")
            raise TextEncoderError(f"ce worker ne peut pas changer d'encodeur de texte "
                                   f"(demandé : {text_encoder})")
        encoder = None if text_encoder is KEEP_ENCODER else text_encoder
        log.info("changement de modèle : %s → %s%s", self.gate.model, model,
                 f" (encodeur {encoder})" if encoder else "")
        t0 = time.perf_counter()
        self.engine = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        # Les fabriques sans encodeur au choix (tests, anciens appels) gardent leur forme.
        self.engine = self.engine_factory(model, text_encoder=encoder) if encoder \
            else self.engine_factory(model)
        self.gate.model = model
        self.gate.text_encoder = encoder
        elapsed = time.perf_counter() - t0
        owner.reg.switch_s = round(0.5 * owner.reg.switch_s + 0.5 * elapsed, 1)
        log.info("%s chargé en %.1f s", model, elapsed)

    def _run_task(self, task: TaskAssignment) -> bytes:
        """Exécute une tâche avec le bon modèle ; sur le GPU, une étape à la fois."""
        if task.kind == StepKind.UPSCALE and not runs_model(task.request, task.kind):
            with self.gate.use(), self._exec_lock:  # super-résolution seule, sur le GPU
                return self.execute(task)
        if not runs_model(task.request, task.kind):  # analyse : sans modèle ni GPU
            return self.execute(task)
        model = task.request.model
        encoder = task.request.text_encoder if uses_text_encoder(task.request, task.kind) \
            else KEEP_ENCODER
        while True:
            if self._needs_switch(model, encoder):
                self._switch_model(model, encoder)
            with self.gate.use():
                if self._needs_switch(model, encoder):  # changé entre-temps par une autre voie
                    continue
                self._sync_model()
                # L'enrichissement du prompt passe toujours par le GPU.
                on_cpu = (task.kind == StepKind.ENCODE and encodes_on_cpu(self.engine)
                          and not task.request.enhance_prompt)
                with contextlib.nullcontext() if on_cpu else self._exec_lock:
                    self.executing = True
                    try:
                        return self.execute(task)
                    finally:
                        self.executing = False
                        self._last_exec_end = time.monotonic()

    def execute(self, task: TaskAssignment) -> bytes:
        from fresque.pipelines.flux2_klein import StageTimings

        req = task.request
        if task.kind == StepKind.ANALYZE:
            return self._analyze(task)
        if task.kind == StepKind.MATTE:
            return self._matte(task)
        if task.kind == StepKind.MESH3D:
            return self._mesh3d(task)
        timings = StageTimings()
        if task.kind == StepKind.UPSCALE:
            return self._upscale(task, timings)
        if task.kind == StepKind.FACE:
            self._require_flux2("Détail du visage")
            return self._face_detail(task, timings)
        if task.kind == StepKind.ENCODE:
            if not req.enhance_prompt:
                return tensor_to_bytes(self.engine.encode(req.prompt, timings))
            # Prompt réécrit par le pup, joint aux embeddings pour le coordinateur.
            enhanced = self._enhance(req)
            return tensor_to_bytes(self.engine.encode(enhanced, timings),
                                   {"enhanced_prompt": enhanced})
        if task.kind == StepKind.DENOISE:
            embeds = bytes_to_tensor(self._input(task))
            kwargs = {"images": [self._reference(i) for i in req.images]} if req.images else {}
            if req.morphology is not None:
                self._require_flux2("Morphologie")
                kwargs.update(self._morphology(task, kwargs.get("images", []), timings))
            if req.identity is not None:
                self._require_flux2("Identité du visage")
                close_up, guide = self._identity(req.identity)
                if close_up is not None:
                    kwargs["images"] = [*kwargs.get("images", []), close_up]
                if guide is not None:
                    kwargs["identity"] = guide
            if req.loras:
                kwargs["loras"] = [(self._lora_path(s.name), s.strength)
                                   for s in req.loras] + kwargs.get("loras", [])
            latents = self.engine.denoise(
                embeds, width=req.width, height=req.height, steps=req.steps,
                guidance=req.guidance, seed=req.seed, timings=timings,
                progress=lambda f, preview=None: self._report_progress(
                    task.task_id, f, preview),
                **kwargs,
            )
            return tensor_to_bytes(latents)
        latents = bytes_to_tensor(self._input(task))
        image = self.engine.decode(latents, timings)
        return self._png(image, task)

    def _lora_path(self, name: str):
        from fresque.lora import LoraError

        if name not in self._lora_paths:
            self._refresh_models(force=True)
        if name not in self._lora_paths:
            raise LoraError(f"LoRA introuvable sur {self.reg.name} : {name}")
        return self._lora_paths[name]

    def _upload(self, image_id: str) -> bytes:
        """Image envoyée à l'application (gardée en cache local)."""
        with self._blobs_lock:
            data = self.local_blobs.get(f"upload:{image_id}")
        if data is None:
            r = self.http.get(self._url(f"/uploads/{image_id}"))
            r.raise_for_status()
            data = r.content
            self._remember(f"upload:{image_id}", data)
        return data

    def _reference(self, image_id: str):
        """Image de référence, pour le débruitage."""
        from PIL import Image

        image = Image.open(io.BytesIO(self._upload(image_id)))
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            # Image détourée : fond blanc plutôt que les couleurs cachées sous la
            # transparence.
            image = image.convert("RGBA")
            white = Image.new("RGBA", image.size, (255, 255, 255, 255))
            return Image.alpha_composite(white, image).convert("RGB")
        return image.convert("RGB")

    def _matte(self, task: TaskAssignment) -> bytes:
        """Suppression de l'arrière-plan (image produite, ou image envoyée), sur CPU."""
        source = task.request.source_image
        data = self._upload(source) if source and not task.input_blob else self._input(task)
        return self._background().remove(data)

    def _background(self):
        """BiRefNet, créé au premier besoin et partagé par les voies de la machine
        (détourage et silhouette de « Morphologie ») : une seule copie en mémoire."""
        owner = self.leader or self
        with owner._shared_lock:
            if owner._remover is None:
                if self.remover_factory is None:
                    from pathlib import Path

                    from fresque.background import BackgroundRemover

                    self.remover_factory = lambda: BackgroundRemover(Path("models") / "background")
                owner._remover = self.remover_factory()
            return owner._remover

    def _mesh3d_pipe(self):
        """TRELLIS.2, créé au premier besoin et partagé par les voies de la machine. Ses
        modèles restent en RAM entre deux tâches et ne passent sur le GPU qu'un à la
        fois, le temps de leur étape."""
        owner = self.leader or self
        with owner._shared_lock:
            if owner._trellis is None:
                if self.mesh3d_factory is None:
                    from pathlib import Path

                    self.mesh3d_factory = lambda: default_trellis([Path("models")])
                pipe = self.mesh3d_factory()
                # Image sans transparence : détourée par le BiRefNet de la machine.
                if getattr(pipe, "mask_fn", None) is None:
                    pipe.mask_fn = lambda image: self._background().mask(image)
                owner._trellis = pipe
            return owner._trellis

    def _mesh3d(self, task: TaskAssignment) -> bytes:
        """Image détourée (PNG) → modèle 3D texturé (GLB), sur le GPU. Le moteur de
        génération y laisse sa place si la VRAM libre ne suffit pas."""
        import tempfile
        from pathlib import Path

        from PIL import Image

        from fresque.trellis2.export import to_glb

        spec = task.request.mesh3d
        image = Image.open(io.BytesIO(self._input(task)))
        image.load()
        views = [Image.open(io.BytesIO(self._upload(v))) for v in spec.views]
        pipe = self._mesh3d_pipe()
        stages = iter(MESH3D_STAGES)

        def progress(_label: str) -> None:
            fraction = next(stages, None)
            if fraction is not None:
                self._report_progress(task.task_id, fraction)

        with self.gate.use(), self._exec_lock:  # ni changement de modèle ni autre étape
            self.executing = True
            try:
                self._make_room(MESH3D_VRAM_MIB[spec.resolution])
                result = pipe.run(image, views=views, seed=spec.seed, resolution=spec.resolution,
                                  progress=progress)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "model.glb"
                    to_glb(result, path, target_faces=spec.faces, texture_size=spec.texture,
                           device=str(pipe.device), progress=progress,
                           normal_map=spec.relief, occlusion=spec.relief,
                           **({} if spec.fill_holes else {"max_hole": 0.0}))
                    return path.read_bytes()
            finally:
                self.executing = False
                self._last_exec_end = time.monotonic()
                (self.leader or self)._trellis_used = time.monotonic()

    def _drop_idle_trellis(self) -> None:
        """TRELLIS.2 occupe ~15 Go de RAM : libéré quand aucune tâche 3D n'est venue
        depuis `MESH3D_KEEP_S` (les tâches d'un lot, elles, s'enchaînent sans
        rechargement)."""
        if self._trellis is None or time.monotonic() - self._trellis_used < MESH3D_KEEP_S:
            return
        if not self._exec_lock.acquire(blocking=False):  # une étape est en cours
            return
        try:
            with self._shared_lock:
                self._trellis = None
            gc.collect()
            log.info("TRELLIS.2 libéré de la mémoire (inutilisé depuis %d s)", MESH3D_KEEP_S)
        finally:
            self._exec_lock.release()

    def _upsampler_model(self):
        """Pup de FLUX 3, créé au premier besoin et partagé par les voies de la machine."""
        owner = self.leader or self
        with owner._shared_lock:
            if owner._upsampler is None:
                if self.upsampler_factory is None:
                    from pathlib import Path

                    self.upsampler_factory = lambda: default_upsampler(
                        [Path("models")], Path("cache") / "quantized")
                owner._upsampler = self.upsampler_factory()
                log.info("pup chargé en %.1f s (%s)", getattr(owner._upsampler, "load_s", 0),
                         "cache" if getattr(owner._upsampler, "from_cache", False)
                         else "conversion du GGUF")
            return owner._upsampler

    def _enhance(self, req) -> str:
        """Prompt réécrit par le pup : légende détaillée, en mode édition s'il y a des
        références. Le moteur de génération rend d'abord sa VRAM ; le pup repart en RAM
        juste après (FLUX 3 retrouve toute la carte)."""
        size = (req.width, req.height) if not req.images else (None, None)
        key = (req.prompt, tuple(req.images), *size)
        owner = self.leader or self
        with owner._shared_lock:
            if key in self._enhanced:
                self._enhanced.move_to_end(key)
                return self._enhanced[key]
        images = [self._reference(i) for i in req.images]
        # VRAM rendue d'abord : le premier chargement place aussitôt le pup sur le GPU
        # (sinon pic mesuré à 15,6 Go sur 16 avec FLUX 3 encore en place).
        if self.engine is not None:
            self.engine.release_vram()
        upsampler = self._upsampler_model()
        t0 = time.perf_counter()
        try:
            text = upsampler(req.prompt, images, width=size[0], height=size[1])
        finally:
            upsampler.offload()
            owner._upsampler_used = time.monotonic()
        stats = getattr(upsampler, "last_stats", {})
        log.info("prompt enrichi en %.1f s (%s jetons produits, mode %s)",
                 time.perf_counter() - t0, stats.get("new_tokens", "?"),
                 "i2i" if images else "t2i")
        with owner._shared_lock:
            self._enhanced[key] = text
            while len(self._enhanced) > UPSAMPLER_CACHE:
                self._enhanced.popitem(last=False)
        return text

    def _drop_idle_upsampler(self) -> None:
        """Le pup (~7 Go de RAM en NF4) est libéré après `UPSAMPLER_KEEP_S` sans usage."""
        if self._upsampler is None or \
                time.monotonic() - self._upsampler_used < UPSAMPLER_KEEP_S:
            return
        if not self._exec_lock.acquire(blocking=False):
            return
        try:
            with self._shared_lock:
                self._upsampler = None
            gc.collect()
            log.info("pup libéré de la mémoire (inutilisé depuis %d s)", UPSAMPLER_KEEP_S)
        finally:
            self._exec_lock.release()

    def _make_room(self, need_mib: int) -> None:
        """Renvoie les modèles de génération en RAM si la VRAM libre manque."""
        try:
            import torch
        except ImportError:
            return
        if not torch.cuda.is_available() or self.engine is None:
            return
        free, _ = torch.cuda.mem_get_info()
        if free // 2**20 < need_mib:
            log.info("VRAM libérée pour le modèle 3D (%d Mio libres, %d nécessaires)",
                     free // 2**20, need_mib)
            self.engine.release_vram()

    def _faces(self):
        """Analyseur de visages (YuNet + SFace), créé au premier besoin."""
        if self._analyzer is None:
            if self.analyzer_factory is None:
                from pathlib import Path

                from fresque.faces import FaceAnalyzer

                self.analyzer_factory = lambda: FaceAnalyzer(Path("models") / "faces")
            self._analyzer = self.analyzer_factory()
        return self._analyzer

    def _analyze(self, task: TaskAssignment) -> bytes:
        """Analyse des visages de l'image produite (PNG reçu), sur CPU."""
        ref = task.request.face_reference
        result = self._faces().analyze(self._input(task), self._upload(ref) if ref else None)
        return json.dumps(result).encode()

    def _body_estimator(self):
        """SAM 3D Body (nœud « Morphologie »), chargé au premier besoin."""
        if self._body is None:
            if self.body_factory is None:
                from pathlib import Path

                from fresque.body import BodyEstimator, find_checkpoint

                def factory(remover):
                    ckpt = find_checkpoint(Path("models"))
                    if ckpt is None:
                        raise ValueError(MISSING_BODY_MODEL)
                    return BodyEstimator(ckpt, Path("models"), remover=remover)

                self.body_factory = factory
            self._body = self.body_factory(self._background())
        return self._body

    def _depth_lora(self):
        """Chemin du LoRA « refcontrol » de profondeur, parmi les LoRA présents."""
        from fresque.nodes import MORPHOLOGY_LORA

        for refresh in (False, True):
            if refresh:
                self._refresh_models(force=True)
            names = sorted(n for n in self._lora_paths if MORPHOLOGY_LORA in n.lower())
            if names:
                return self._lora_paths[names[0]]
        raise ValueError("« Morphologie » : LoRA de profondeur introuvable (fichier "
                         "flux2_klein_9b_refcontrol_depth.safetensors dans models/loras)")

    def _morphology(self, task: TaskAssignment, others: list, timings) -> dict:
        """Corps de la personne dans la pose voulue : carte de profondeur (image 1), photo
        de la personne (image 2), autres références, et LoRA de profondeur."""
        req, spec = task.request, task.request.morphology
        lora = self._depth_lora()
        body = self._body_estimator()
        person_img = self._reference(spec.person)
        person = body.estimate(person_img, fit=spec.fit, key=spec.person)
        if spec.pose:
            pose = body.estimate(self._reference(spec.pose), fit=0, key=spec.pose)
        else:  # esquisse du prompt, dont la pose est reprise
            loras = [(self._lora_path(s.name), s.strength) for s in req.loras]
            embeds = self.engine.encode(spec.draft_prompt, timings)
            latents = self.engine.denoise(
                embeds, width=req.width, height=req.height, steps=spec.draft_steps,
                guidance=req.guidance, seed=req.seed, timings=timings,
                images=[person_img, *others], loras=loras,
                progress=lambda f, preview=None: self._report_progress(
                    task.task_id, 0.3 * f, preview))
            pose = body.estimate(self.engine.decode(latents, timings), fit=0)
        depth = body.depth_map(person, pose, (req.width, req.height))
        return {"images": [depth, person_img, *others], "loras": [(lora, spec.strength)]}

    def _identity(self, spec):
        """Gros plan du visage de référence et guide d'identité du débruitage (aucun
        guide si la force est nulle). Sans visage détecté : erreur explicite."""
        from fresque import identity, onnx_torch

        image = self._reference(spec.reference)
        faces = self._faces().boxes(image)
        if not faces:
            raise ValueError("aucun visage détecté sur la photo de référence de "
                             "« Identité du visage »")
        face = faces[0]
        close_up = identity.close_up(image, face) if spec.close_up else None
        if spec.strength <= 0:
            return close_up, None
        device = getattr(self.engine, "device", "cpu")
        if self._sface is None:
            self._sface = onnx_torch.load(self._faces().paths["recognizer"]).to(device)
        ref = identity.feature(self._sface, image, face, device)
        guide = identity.IdentityGuide(ref, self._faces().boxes, self._sface,
                                       strength=spec.strength)
        return close_up, guide

    def _face_detail(self, task: TaskAssignment, timings) -> bytes:
        """Visage de l'image produite régénéré en gros plan, puis recollé."""
        from PIL import Image

        from fresque.face_detail import refine

        req, spec = task.request, task.request.face_detail
        loras = [(self._lora_path(s.name), s.strength) for s in req.loras] \
            if spec.loras and req.loras else []

        def generate(images, width, height, prompt, attempt=0):
            embeds = self.engine.encode(prompt, timings)
            latents = self.engine.denoise(
                embeds, width=width, height=height, steps=spec.steps, guidance=req.guidance,
                seed=req.seed + attempt, timings=timings, images=images, loras=loras,
                progress=lambda f, preview=None: self._report_progress(
                    task.task_id, (attempt + f) / spec.attempts, preview))
            return self.engine.decode(latents, timings)

        image = Image.open(io.BytesIO(self._input(task))).convert("RGB")
        reference = self._reference(spec.reference) if spec.reference else None
        out = refine(image, detect=self._faces().boxes, generate=generate,
                     reference=reference, margin=spec.margin, extra=spec.prompt,
                     attempts=spec.attempts,
                     compare=getattr(self._faces(), "similarity", None))
        return self._png(out, task)

    def _upscaler_for(self, name: str):
        """Réseau de super-résolution `name` ("" : celui par défaut), gardé chargé."""
        from pathlib import Path

        import torch

        from fresque.upscale import Upscaler, default_model, find_models

        owner = self.leader or self
        provider = self.upscalers_provider or (lambda: find_models([Path("models")]))
        found = provider()
        name = name or default_model(found)
        if not name:
            raise ValueError(MISSING_UPSCALER)
        if name not in found:
            raise ValueError(f"« Agrandissement » : modèle introuvable : {name}")
        with owner._shared_lock:
            if owner._upscaler is None or owner._upscaler.name != name:
                owner._upscaler = None
                owner._upscaler = Upscaler(found[name], "cuda" if torch.cuda.is_available()
                                           else "cpu")
            return owner._upscaler

    def _upscale(self, task: TaskAssignment, timings) -> bytes:
        """Image agrandie : super-résolution par tuiles, puis raffinage facultatif de
        chaque tuile par le modèle chargé (img2img à faible débruitage)."""
        from PIL import Image

        from fresque import upscale

        req, spec = task.request, task.request.upscale
        source = req.source_image
        data = self._upload(source) if source and not task.input_blob else self._input(task)
        image = Image.open(io.BytesIO(data))
        image.load()
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGBA" if "transparency" in image.info else "RGB")
        upscaler = self._upscaler_for(spec.upscaler)
        share = 0.25 if spec.refine > 0 else 1.0  # part de la super-résolution
        self._make_room(UPSCALE_VRAM_MIB)
        big = upscale.super_resolve(
            image, upscaler, spec.factor,
            progress=lambda f: self._report_progress(task.task_id, share * min(f, 1.0)))
        if spec.refine > 0:
            prompt = upscale.REFINE_PROMPT + (f", {spec.prompt}" if spec.prompt else "")
            embeds = self.engine.encode(prompt, timings)
            faces = []
            if spec.protect_faces:
                try:
                    faces = self._faces().boxes(big)
                except Exception as exc:  # détecteur absent : raffinage sans protection
                    log.warning("visages non détectés (%s) : raffinage sans protection", exc)
            boxes = [(b[0], b[1], b[2], b[3]) for b in faces]

            def generate(tile, index):
                latents = self.engine.denoise(
                    embeds, width=tile.size[0], height=tile.size[1], steps=spec.steps,
                    guidance=req.guidance, seed=req.seed + index, timings=timings,
                    init_image=tile, strength=spec.refine)
                return self.engine.decode(latents, timings)

            big = upscale.refine(
                big, generate, faces=boxes,
                progress=lambda f: self._report_progress(task.task_id, share + (1 - share) * f))
        return self._png(big, task)

    def _require_flux2(self, what: str) -> None:
        """Fonction propre à FLUX.2 (nœud ou LoRA), demandée avec un modèle FLUX 3."""
        if not getattr(self.engine, "supports_flux2_only", True):
            from fresque.pipelines.flux3_klein import flux2_only

            raise flux2_only(what)

    def _report_progress(self, task_id: str, fraction: float,
                         preview: bytes | None = None) -> None:
        """Progression de l'étape en cours, avec un aperçu JPEG éventuel, pour
        l'éditeur ; un échec est sans gravité."""
        try:
            r = self.http.post(self._url(f"/tasks/{task_id}/progress"),
                               params={"worker": self.reg.name, "value": round(fraction, 3)},
                               content=preview or b"",
                               headers={"Content-Type": "image/jpeg"} if preview else None,
                               timeout=2.0)
        except Exception as exc:
            log.debug("progression non transmise : %s", exc)
            return
        if r.status_code == 410:  # arrêtée : on sort du débruitage dès cette étape
            raise TaskCancelled(task_id)

    def _png(self, image, task: TaskAssignment) -> bytes:
        from PIL.PngImagePlugin import PngInfo

        meta = PngInfo()
        info = task.request.model_dump() | {"job": task.job_id, "decoded_by": self.reg.name}
        # Fichier de l'encodeur de texte (utile en mode automatique) : celui du moteur, s'il
        # est bien celui de la demande.
        used = getattr(self.engine, "text_encoder_name", None)
        if isinstance(used, str) and self.gate.text_encoder == task.request.text_encoder:
            info["text_encoder_file"] = used
        meta.add_text("fresque", json.dumps(info, ensure_ascii=False))
        buf = io.BytesIO()
        image.save(buf, format="PNG", pnginfo=meta)
        return buf.getvalue()

    def _remember(self, blob_id: str, data: bytes) -> None:
        with self._blobs_lock:
            self.local_blobs[blob_id] = data
            while len(self.local_blobs) > 8:
                self.local_blobs.popitem(last=False)

    def _learn(self, kind: StepKind, seconds: float) -> None:
        old = self.estimates.get(kind)
        self.estimates[kind] = round(seconds if old is None else 0.7 * old + 0.3 * seconds, 3)
        self._by_model[self.reg.model] = self.estimates
        if self.estimates_file is not None:
            try:
                self.estimates_file.parent.mkdir(parents=True, exist_ok=True)
                self.estimates_file.write_text(json.dumps(
                    {m: {k.value: v for k, v in est.items()} for m, est in self._by_model.items()}
                ), encoding="utf-8")
            except OSError as exc:
                log.warning("estimations non enregistrées : %s", exc)

    def _set_hold(self, reason: str | None) -> None:
        """Réservation du GPU demandée (ou levée) par le coordinateur."""
        if reason and not self._held:
            log.info("GPU réservé : %s (pause)", reason)
            self._held, self.paused, self._release_pending = reason, True, True
            self._release_if_pending()
        elif not reason and self._held:
            log.info("réservation du GPU levée : reprise")
            self._held, self.paused, self._release_pending = None, False, False

    def _free_for_hold(self) -> None:
        """GPU réservé : pup et TRELLIS.2 quittent aussi la mémoire (rechargés au besoin)."""
        with self._shared_lock:
            self._upsampler = None
            self._trellis = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def run_once(self) -> bool:
        """Une demande de travail ; renvoie True si une tâche a été exécutée."""
        if self.paused:
            self._release_if_pending()
            time.sleep(min(2.0, self.heartbeat_s))
            return False
        task = self.lease()
        if task is None:
            return False
        t0 = time.perf_counter()
        try:
            data = self._run_task(task)
        except TaskCancelled:
            log.info("%s %s arrêté", task.kind, task.job_id)
            # Le coordinateur répond 410 et libère le worker.
            self.http.post(self._url(f"/tasks/{task.task_id}/fail"),
                           params={"worker": self.reg.name},
                           json=TaskFailure(error="arrêté", retryable=False).model_dump())
            return True
        except Exception as exc:
            log.exception("échec de %s", task.task_id)
            from fresque.lora import LoraError
            from fresque.pipelines.flux3_klein import Flux2OnlyError

            # Un LoRA incompatible le sera aussi ailleurs, comme un nœud propre à FLUX.2
            # avec FLUX 3 : inutile de réessayer.
            failure = TaskFailure(error=f"{type(exc).__name__}: {exc}",
                                  retryable=not isinstance(
                                      exc, (LoraError, Flux2OnlyError, TextEncoderError,
                                            UpsamplerError)))
            self.http.post(self._url(f"/tasks/{task.task_id}/fail"),
                           params={"worker": self.reg.name}, json=failure.model_dump())
            return True
        self._release_if_pending()  # pause survenue pendant la tâche
        duration = time.perf_counter() - t0
        self._learn(task.kind, duration)
        self._remember(output_blob_id(task.task_id), data)
        r = self._send_result(task, data, duration)
        if r.status_code == 410:  # arrêtée pendant le calcul : résultat inutile
            log.info("%s %s arrêté (résultat ignoré)", task.kind, task.job_id)
            return True
        r.raise_for_status()
        log.info("%s %s en %.2f s", task.kind, task.job_id, duration)
        return True

    def _send_result(self, task: TaskAssignment, data: bytes, duration: float,
                     delays: tuple[float, ...] = (2, 4, 8, 15, 30, 30, 30, 30)):
        """Envoie le résultat d'une tâche. Un coordinateur injoignable ou débordé un
        moment (processus figé par un long calcul, réseau) ne doit pas faire perdre
        des minutes de calcul : on réessaie pendant environ 3 minutes. Le coordinateur
        accepte un envoi répété."""
        import httpx

        for delay in (*delays, None):
            try:
                r = self.http.post(
                    self._url(f"/tasks/{task.task_id}/complete"),
                    params={"worker": self.reg.name}, content=data,
                    headers={META_HEADER: json.dumps({"duration_s": round(duration, 3)})})
            except httpx.TransportError as exc:
                if delay is None:
                    raise
                log.warning("résultat de %s non transmis (%s) ; nouvel essai dans %.0f s",
                            task.task_id, exc, delay)
            else:
                if r.status_code < 500 or delay is None:
                    return r
                log.warning("résultat de %s refusé (%s) ; nouvel essai dans %.0f s",
                            task.task_id, r.status_code, delay)
            if self._stop.wait(delay):
                raise RuntimeError("worker arrêté")
        raise AssertionError("inatteignable")

    def run(self) -> None:
        while True:
            try:
                self.register()
                break
            except Exception as exc:
                log.warning("coordinateur injoignable (%s), nouvel essai dans 2 s", exc)
                time.sleep(2)
        threading.Thread(target=self._heartbeat_loop, daemon=True).start()
        if self._sampler is not None:
            threading.Thread(target=self._metrics_loop, daemon=True).start()
        while not self._stop.is_set():
            try:
                self.run_once()
            except Exception as exc:
                log.warning("erreur de communication : %s ; nouvel essai dans 3 s", exc)
                time.sleep(3)

    def stop(self) -> None:
        self._stop.set()

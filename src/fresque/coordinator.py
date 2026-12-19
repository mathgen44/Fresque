"""Coordinateur : file de tâches, registre des workers, répartition, API HTTP.

Une génération (job) se découpe en trois tâches enchaînées : encode → denoise →
decode. Les workers viennent chercher du travail (attente longue sur `lease`) pour
les rôles qu'ils savent tenir ; les résultats intermédiaires (embeddings, latents)
transitent par le coordinateur sous forme d'octets opaques (safetensors).

Répartition (planificateur v2) : à chaque événement, la file entière est simulée,
y compris les étapes pas encore prêtes. Pour chaque job, dans l'ordre d'arrivée,
chaque étape est affectée en prévision au worker qui la *terminerait* le plus tôt,
compte tenu de son occupation (tâche en cours et étapes déjà prévues pour lui), de
la fin prévue de l'étape précédente et d'un coût de transfert si le job change de
machine. Une tâche prête n'est remise que si son worker prévu attend maintenant :
une tâche peut ainsi attendre un worker rapide bientôt libre, et un worker lent
mais inactif reçoit un job entier dès que la file est assez longue pour qu'il le
termine avant les autres (anticipation). Un worker qui ne donne plus signe de vie
voit ses tâches remises en file : c'est le repli automatique.

Ce module ne dépend pas de PyTorch.
"""

# Pas de `from __future__ import annotations` : FastAPI doit pouvoir résoudre les
# annotations des routes, dont certains types sont importés dans `create_app`.
import asyncio
import contextlib
import json
import logging
import platform
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from fresque.protocol import (
    API_PREFIX,
    IMAGE_STEPS,
    GenerateRequest,
    Heartbeat,
    HeartbeatReply,
    JobView,
    Metrics,
    State,
    StepKind,
    TaskAssignment,
    TaskFailure,
    TaskView,
    WorkerRegistration,
    WorkerView,
    job_steps,
    output_blob_id,
    runs_model,
    uses_loras,
    uses_text_encoder,
)

METRICS_HISTORY = 80  # ~2 minutes à une mesure toutes les 1,5 s
METRICS_STALE_S = 10.0

# Durées par défaut tant qu'un worker n'a rien mesuré (s).
DEFAULT_ESTIMATES = {StepKind.ENCODE: 2.0, StepKind.DENOISE: 5.0, StepKind.DECODE: 1.0,
                     StepKind.ANALYZE: 0.3, StepKind.MATTE: 5.0,
                     StepKind.FACE: 8.0, StepKind.MESH3D: 90.0, StepKind.UPSCALE: 10.0}
# Coût d'un changement de machine entre deux étapes d'un job (envoi + téléchargement
# des embeddings ~7,5 Mo ou des latents ~1 Mo sur le réseau local).
TRANSFER_S = 0.2


def safetensors_metadata(data: bytes) -> dict:
    """Métadonnées (`__metadata__`) d'un safetensors en mémoire, sans PyTorch."""
    import struct

    try:
        (length,) = struct.unpack("<Q", data[:8])
        return json.loads(data[8:8 + length]).get("__metadata__") or {}
    except (struct.error, ValueError, AttributeError):
        return {}


@dataclass
class Task:
    id: str
    job_id: str
    kind: StepKind
    state: State = State.QUEUED
    worker: str | None = None
    attempts: int = 0
    input_blob: str | None = None
    output_blob: str | None = None
    leased_at: float | None = None
    # Dernier signe de vie de la tâche (attribution, progression) : le délai des
    # tâches trop longues part de là.
    active_at: float | None = None
    # Worker qui l'exécutait avant qu'elle soit remise en file : il peut la reprendre
    # tant qu'aucun autre ne l'a prise (résultat arrivé juste après l'expiration).
    last_worker: str | None = None
    duration_s: float | None = None
    progress: float | None = None  # 0 → 1, déclaré par le worker pendant l'étape
    preview: bytes | None = None  # dernier aperçu (JPEG) envoyé pendant l'étape
    preview_n: int = 0
    failed_on: set[str] = field(default_factory=set)  # workers qui ont échoué dessus


@dataclass
class Job:
    id: str
    request: GenerateRequest
    tasks: list[Task]
    created_at: float
    state: State = State.QUEUED
    finished_at: float | None = None
    error: str | None = None
    file: str | None = None  # image enregistrée (chemin relatif au dossier des images)
    analysis: dict | None = None  # analyse des visages (étape facultative)
    files: dict = field(default_factory=dict)  # images intermédiaires enregistrées
    model_file: str | None = None  # modèle 3D enregistré (GLB)
    finished: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class WorkerState:
    reg: WorkerRegistration
    last_seen: float
    paused: bool = False
    pause_reason: str | None = None
    busy_with: str | None = None
    completed: int = 0
    waiter: asyncio.Future | None = None
    metrics: Metrics | None = None
    metrics_at: float = 0.0
    history: deque = field(default_factory=lambda: deque(maxlen=METRICS_HISTORY))
    rescanned: int = 0  # dernière demande de relecture des dossiers traitée

    @property
    def models(self) -> set[str]:
        """Modèles que ce worker peut servir : présents sur sa machine, ou chargé."""
        return {*self.reg.models, self.reg.model}

    def has_text_encoder(self, model: str, name: str | None) -> bool:
        """Ce worker a-t-il l'encodeur `name` pour `model` ? (None : automatique, toujours.)
        Un worker qui n'annonce pas ses encodeurs (ancienne version) est cru capable :
        il refusera lui-même un encodeur qu'il n'a pas."""
        if name is None or model not in self.reg.text_encoders:
            return True
        return name in self.reg.text_encoders[model]

    def estimate(self, kind: StepKind) -> float:
        return self.reg.estimates.get(kind, DEFAULT_ESTIMATES[kind])

    @property
    def waiting(self) -> bool:
        return self.waiter is not None and not self.waiter.done()


class CoordinatorError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Coordinator:
    def __init__(
        self,
        *,
        heartbeat_timeout_s: float = 20.0,
        lease_timeout_s: float = 600.0,
        max_attempts: int = 3,
        job_ttl_s: float = 3600.0,
        clock=time.monotonic,
        outputs_dir=None,
        settings_file=None,
    ):
        """`outputs_dir` : dossier où chaque image terminée est enregistrée (aucun si None).
        `settings_file` : réglages conservés d'un démarrage à l'autre (workers désactivés)."""
        self.settings_file = Path(settings_file) if settings_file else None
        self.disabled: set[str] = set()
        self.rescan_epoch = 0  # demandes de relecture des modèles et LoRA (éditeur)
        if self.settings_file and self.settings_file.is_file():
            try:
                saved = json.loads(self.settings_file.read_text(encoding="utf-8"))
                self.disabled = set(saved.get("disabled", []))
            except (ValueError, OSError) as exc:
                logging.getLogger("fresque").warning("réglages illisibles (%s)", exc)
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.lease_timeout_s = lease_timeout_s
        self.max_attempts = max_attempts
        self.job_ttl_s = job_ttl_s
        self.clock = clock
        self.outputs_dir = outputs_dir
        self.jobs: dict[str, Job] = {}
        self.tasks: dict[str, Task] = {}
        self.workers: dict[str, WorkerState] = {}
        self.blobs: dict[str, bytes] = {}
        self.ready: list[Task] = []
        self._reaped_at: float | None = None
        # Appelés à la fin réussie d'un job (passes successives d'un workflow).
        self.job_done_hooks: list = []
        # GPU réservé (entraînement d'un LoRA…) : {machine: (raison, échéance)}, None
        # pour toutes les machines. Les workers concernés se mettent en pause ; la
        # réservation tombe d'elle-même si elle n'est pas renouvelée.
        self._holds: dict[str | None, tuple[str, float]] = {}
        self.host = platform.node()  # machine du coordinateur (et de son worker local)

    # --- Réservation du GPU -----------------------------------------------------

    def set_hold(self, reason: str, seconds: float, host: str | None = None) -> None:
        """Réserve le GPU de la machine `host` (None : de toutes les machines)."""
        self._holds[host or None] = (reason, self.clock() + seconds)

    def clear_hold(self, host: str | None = None) -> None:
        self._holds.pop(host or None, None)
        self._dispatch()

    def hold_reason(self, host: str | None = None) -> str | None:
        """Réservation qui s'applique à la machine `host` (ou réservation générale)."""
        now = self.clock()
        for key in [k for k, (_, end) in self._holds.items() if now >= end]:
            del self._holds[key]
        for key in (None, host) if host else (None,):
            if key in self._holds:
                return self._holds[key][0]
        return None

    def held_hosts(self) -> dict[str, str]:
        """Machines dont le GPU est réservé : {machine: raison} (hors réservation générale)."""
        self.hold_reason()
        return {k: r for k, (r, _) in self._holds.items() if k}

    # --- Jobs -------------------------------------------------------------------

    def text_encoders(self) -> dict[str, list[str]]:
        """Encodeurs de texte au choix pour chaque modèle, réunis sur les workers joignables
        (le premier : choix automatique de la première machine qui l'annonce)."""
        found: dict[str, list[str]] = {}
        for w in self.workers.values():
            if not self.alive(w):
                continue
            for model, names in w.reg.text_encoders.items():
                known = found.setdefault(model, [])
                known += [n for n in names if n not in known]
        return found

    def check_text_encoder(self, request: GenerateRequest) -> None:
        """Refuse un encodeur de texte qu'aucune machine n'a pour ce modèle (quand les
        machines qui servent le modèle annoncent leurs encodeurs)."""
        if request.text_encoder is None:
            return
        known = self.text_encoders()
        if request.model in known and request.text_encoder not in known[request.model]:
            choices = ", ".join(known[request.model]) or "aucun"
            raise CoordinatorError(
                422, f"encodeur de texte « {request.text_encoder} » incompatible avec "
                     f"{request.model} ou absent (au choix : automatique, {choices})")

    def submit(self, request: GenerateRequest) -> Job:
        self.check_text_encoder(request)
        if request.enhanced_prompt is not None:  # rempli par Fresque, pas par le client
            request = request.model_copy(update={"enhanced_prompt": None})
        job_id = uuid.uuid4().hex[:12]
        tasks = [Task(f"{job_id}-{k.value}", job_id, k) for k in job_steps(request)]
        job = Job(job_id, request, tasks, created_at=self.clock())
        self.jobs[job_id] = job
        for t in tasks:
            self.tasks[t.id] = t
        self.ready.append(tasks[0])
        self._dispatch()
        return job

    def job(self, job_id: str) -> Job:
        if job_id not in self.jobs:
            raise CoordinatorError(404, f"job inconnu : {job_id}")
        return self.jobs[job_id]

    def view(self, job: Job) -> JobView:
        return JobView(
            id=job.id,
            state=job.state,
            request=job.request,
            tasks=[
                TaskView(kind=t.kind, state=t.state, worker=t.worker, attempts=t.attempts,
                         duration_s=t.duration_s, progress=t.progress,
                         preview_url=f"{API_PREFIX}/tasks/{t.id}/preview?n={t.preview_n}"
                         if t.preview is not None and t.state == State.RUNNING else None)
                for t in job.tasks
            ],
            created_at=job.created_at,
            finished_at=job.finished_at,
            error=job.error,
            image_url=f"{API_PREFIX}/jobs/{job.id}/image" if job.state == State.DONE else None,
            file=job.file,
            analysis=job.analysis,
            files=job.files,
            model_url=f"{API_PREFIX}/jobs/{job.id}/model"
            if job.state == State.DONE and self._mesh_task(job) else None,
            model_file=job.model_file,
        )

    def image(self, job_id: str, step: StepKind | None = None) -> bytes:
        """Image du job ; avec `step`, l'image intermédiaire de cette étape (`keep`,
        `preview_steps`)."""
        job = self.job(job_id)
        if job.state != State.DONE:
            raise CoordinatorError(409, f"job {job_id} pas terminé ({job.state})")
        if step is None:
            return self.blobs[self._decode_task(job).output_blob]
        task = next((t for t in job.tasks if t.kind == step), None)
        if (step not in job.request.keep and step not in job.request.preview_steps
                or task is None or task.output_blob not in self.blobs):
            raise CoordinatorError(404, f"aucune image intermédiaire « {step} »")
        return self.blobs[task.output_blob]

    def model(self, job_id: str) -> bytes:
        """Modèle 3D (GLB) du job."""
        job = self.job(job_id)
        if job.state != State.DONE:
            raise CoordinatorError(409, f"job {job_id} pas terminé ({job.state})")
        task = self._mesh_task(job)
        if task is None or task.output_blob not in self.blobs:
            raise CoordinatorError(404, f"aucun modèle 3D pour le job {job_id}")
        return self.blobs[task.output_blob]

    @staticmethod
    def _mesh_task(job: Job) -> Task | None:
        return next((t for t in job.tasks if t.kind == StepKind.MESH3D), None)

    @staticmethod
    def _decode_task(job: Job) -> Task:
        """Tâche qui produit l'image du job : le décodage, ou le détourage qui suit."""
        return [t for t in job.tasks if t.kind in IMAGE_STEPS][-1]

    def preview(self, task_id: str) -> bytes:
        task = self.tasks.get(task_id)
        if task is None or task.preview is None:
            raise CoordinatorError(404, f"aucun aperçu pour {task_id}")
        return task.preview

    # --- Workers ----------------------------------------------------------------

    def register(self, reg: WorkerRegistration) -> None:
        old = self.workers.get(reg.name)
        if old and old.busy_with:  # redémarrage : la tâche en cours est perdue
            self._requeue(self.tasks[old.busy_with], "worker redémarré")
        if old and old.waiting:
            old.waiter.cancel()
        self.workers[reg.name] = WorkerState(reg, last_seen=self.clock())
        self._dispatch()

    def _worker(self, name: str) -> WorkerState:
        if name not in self.workers:
            raise CoordinatorError(404, f"worker inconnu : {name} (s'enregistrer d'abord)")
        w = self.workers[name]
        w.last_seen = self.clock()
        return w

    def request_rescan(self) -> int:
        """Demande à tous les workers de relire leurs modèles et LoRA."""
        self.rescan_epoch += 1
        return self.rescan_epoch

    def rescan_pending(self, epoch: int) -> list[str]:
        """Workers joignables qui n'ont pas encore traité la demande `epoch`."""
        return [n for n, w in self.workers.items() if self.alive(w) and w.rescanned < epoch]

    def heartbeat(self, name: str, hb: Heartbeat) -> HeartbeatReply:
        w = self._worker(name)
        if hb.rescanned is not None:
            w.rescanned = max(w.rescanned, hb.rescanned)
        w.paused, w.pause_reason = hb.paused, hb.pause_reason
        if hb.model:
            w.reg.model = hb.model
        if hb.models is not None:
            w.reg.models = hb.models
        if hb.text_encoders is not None:
            w.reg.text_encoders = hb.text_encoders
        if hb.loras is not None:
            w.reg.loras = hb.loras
        if hb.flux3_loras is not None:
            w.reg.flux3_loras = hb.flux3_loras
        if hb.upscalers is not None:
            w.reg.upscalers = hb.upscalers
        if hb.switch_s is not None:
            w.reg.switch_s = hb.switch_s
        if hb.plan is not None:
            w.reg.plan = hb.plan
        if hb.estimates:
            w.reg.estimates.update(hb.estimates)
        self._dispatch()
        return HeartbeatReply(rescan=self.rescan_epoch if w.rescanned < self.rescan_epoch
                              else None, hold=self.hold_reason(w.reg.host))

    def metrics(self, name: str, m: Metrics) -> None:
        w = self._worker(name)
        w.metrics, w.metrics_at = m, self.clock()

        def pct(used, total):
            return round(100 * used / total, 1) if used is not None and total else None

        w.history.append([m.cpu, pct(m.ram_used_mib, m.ram_total_mib), m.gpu,
                          pct(m.vram_used_mib, m.vram_total_mib)])

    def set_enabled(self, name: str, enabled: bool) -> list[str]:
        """Active ou désactive un worker et ses voies (`<nom>.encodage`…). Un worker
        désactivé termine sa tâche en cours puis n'en reçoit plus. Conservé d'un
        démarrage à l'autre. Renvoie les workers concernés."""
        names = sorted(n for n in {*self.workers, *self.disabled}
                       if n == name or n.startswith(name + "."))
        if not names:
            raise CoordinatorError(404, f"worker inconnu : {name}")
        for n in names:
            if enabled:
                self.disabled.discard(n)
            else:
                self.disabled.add(n)
        self._save_settings()
        self._dispatch()
        return names

    def _save_settings(self) -> None:
        if self.settings_file is None:
            return
        try:
            self.settings_file.parent.mkdir(parents=True, exist_ok=True)
            self.settings_file.write_text(
                json.dumps({"disabled": sorted(self.disabled)}, indent=1), encoding="utf-8")
        except OSError as exc:
            logging.getLogger("fresque").warning("réglages non enregistrés (%s)", exc)

    def alive(self, w: WorkerState) -> bool:
        return self.clock() - w.last_seen <= self.heartbeat_timeout_s

    def worker_views(self) -> list[WorkerView]:
        now = self.clock()
        return [
            WorkerView(
                **w.reg.model_dump(), enabled=w.reg.name not in self.disabled,
                metrics=w.metrics if now - w.metrics_at <= METRICS_STALE_S else None,
                history=list(w.history),
                alive=self.alive(w), paused=w.paused,
                pause_reason=w.pause_reason, busy_with=w.busy_with,
                last_seen_s=round(now - w.last_seen, 1), completed=w.completed,
            )
            for w in self.workers.values()
        ]

    async def lease(self, name: str, wait_s: float) -> Task | None:
        """Attend (au plus `wait_s`) qu'une tâche soit attribuée au worker."""
        w = self._worker(name)
        if w.busy_with:  # le worker a perdu sa tâche précédente sans la rendre
            self._requeue(self.tasks[w.busy_with], "nouvelle demande sans résultat")
        if w.waiting:
            w.waiter.cancel()
        fut = asyncio.get_running_loop().create_future()
        w.waiter = fut
        self._dispatch()
        try:
            return await asyncio.wait_for(asyncio.shield(fut), wait_s)
        except (TimeoutError, asyncio.CancelledError):
            if fut.done() and not fut.cancelled():
                return fut.result()  # attribuée à l'instant de l'expiration
            fut.cancel()
            return None
        finally:
            if w.waiter is fut:
                w.waiter = None
            w.last_seen = self.clock()

    def assignment(self, task: Task) -> TaskAssignment:
        return TaskAssignment(
            task_id=task.id, job_id=task.job_id, kind=task.kind,
            request=self.jobs[task.job_id].request,
            input_blob=task.input_blob,
            input_url=f"{API_PREFIX}/blobs/{task.input_blob}" if task.input_blob else None,
        )

    def blob(self, blob_id: str) -> bytes:
        if blob_id not in self.blobs:
            raise CoordinatorError(404, f"donnée inconnue : {blob_id}")
        return self.blobs[blob_id]

    # --- Résultats ----------------------------------------------------------------

    def _running_task(self, name: str, task_id: str) -> tuple[WorkerState, Task]:
        w = self._worker(name)
        task = self.tasks.get(task_id)
        if task is not None and task.state == State.CANCELLED and task.worker == name:
            # Le worker apprend l'arrêt à son prochain message (progression, fin ou
            # échec) : il est de nouveau libre, et abandonne la tâche (410).
            if w.busy_with == task.id:
                w.busy_with = None
                self._dispatch()
            raise CoordinatorError(410, f"tâche {task_id} arrêtée")
        if (task is not None and task.state == State.QUEUED and task.last_worker == name
                and w.busy_with in (None, task.id) and task in self.ready):
            # Remise en file sans être reprise : le worker la calculait toujours (son
            # coordinateur ne l'entendait plus, délai dépassé…). Elle lui revient.
            self.ready.remove(task)
            task.state, task.worker = State.RUNNING, name
            task.leased_at = task.active_at = self.clock()
            w.busy_with = task.id
            self.jobs[task.job_id].state = State.RUNNING
            logging.getLogger("fresque").info("%s reprend la tâche %s", name, task_id)
        if task is None or task.state != State.RUNNING or task.worker != name:
            raise CoordinatorError(409, f"la tâche {task_id} n'est pas attribuée à {name}")
        return w, task

    def progress(self, name: str, task_id: str, value: float,
                 preview: bytes | None = None) -> None:
        _, task = self._running_task(name, task_id)
        task.active_at = self.clock()
        task.progress = max(0.0, min(1.0, value))
        if preview:
            task.preview, task.preview_n = preview, task.preview_n + 1

    def complete(self, name: str, task_id: str, data: bytes, duration_s: float | None) -> None:
        done = self.tasks.get(task_id)
        if done is not None and done.state == State.DONE and done.worker == name:
            return  # envoi répété (réponse perdue la première fois) : déjà reçu
        w, task = self._running_task(name, task_id)
        job = self.jobs[task.job_id]
        if task.kind == StepKind.ANALYZE:
            import json

            try:
                analysis = json.loads(data)
            except ValueError as exc:
                raise CoordinatorError(400, f"analyse illisible : {exc}") from None
        task.state, task.duration_s, task.preview = State.DONE, duration_s, None
        task.output_blob = output_blob_id(task.id)
        self.blobs[task.output_blob] = data
        w.busy_with, w.completed = None, w.completed + 1
        if task.kind == StepKind.MESH3D:
            job.model_file = self._save_image(job, data, job.request.prefix, ".glb")
        elif task is self._decode_task(job) and job.request.mesh3d is None:
            job.file = self._save_image(job, data, job.request.prefix)
        elif task.kind in job.request.keep:
            job.files[task.kind] = self._save_image(job, data, job.request.keep[task.kind])
        elif task.kind == StepKind.ANALYZE:
            job.analysis = analysis
        if task.kind == StepKind.ENCODE and job.request.enhance_prompt:
            # Prompt réécrit par le pup, joint aux embeddings : les étapes suivantes le
            # reçoivent avec la demande (métadonnées de l'image, éditeur, API).
            enhanced = safetensors_metadata(data).get("enhanced_prompt")
            if enhanced:
                job.request = job.request.model_copy(update={"enhanced_prompt": enhanced})
        index = job.tasks.index(task)
        if index + 1 < len(job.tasks):
            nxt = job.tasks[index + 1]
            nxt.input_blob = task.output_blob
            self.ready.append(nxt)
        else:
            job.state, job.finished_at = State.DONE, self.clock()
            kept = (self._decode_task(job), self._mesh_task(job))
            for t in job.tasks:  # les intermédiaires ne servent plus
                if (t not in kept and t.kind not in job.request.keep
                        and t.kind not in job.request.preview_steps):
                    self.blobs.pop(t.output_blob, None)
            job.finished.set()
            self._job_ended(job)
        self._dispatch()

    def _job_ended(self, job: Job) -> None:
        """Job terminé, en échec ou arrêté : suite du workflow (passe suivante, image
        suivante d'un lot)."""
        for hook in self.job_done_hooks:
            try:
                hook(job)
            except Exception:  # la suite d'un workflow ne doit pas bloquer ce job
                logging.getLogger("fresque").exception("suite du job %s", job.id)

    def _save_image(self, job: Job, data: bytes, prefix: str,
                    suffix: str = ".png") -> str | None:
        """Écrit l'image dans `<dossier>/<date>/<préfixe>_<heure>_g<graine>_<job>.png`
        (ou le modèle 3D en `.glb`) ; renvoie ce chemin relatif."""
        if self.outputs_dir is None or not job.request.save:
            return None
        from datetime import datetime
        from pathlib import Path

        now = datetime.now()
        seed = job.request.mesh3d.seed if suffix == ".glb" else job.request.seed
        rel = Path(now.strftime("%Y-%m-%d")) / (
            f"{prefix}_{now:%H%M%S}_g{seed}_{job.id[:6]}{suffix}"
        )
        try:
            path = Path(self.outputs_dir) / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return rel.as_posix()
        except OSError as exc:  # disque plein, droits… : l'image reste servie par l'API
            job.error = f"image non enregistrée : {exc}"
            return None

    def fail(self, name: str, task_id: str, failure: TaskFailure) -> None:
        w, task = self._running_task(name, task_id)
        w.busy_with = None
        task.failed_on.add(name)
        if failure.retryable:
            self._requeue(task, f"{name} : {failure.error}")
        else:
            self._fail_job(self.jobs[task.job_id], f"{name} : {failure.error}")
        self._dispatch()

    def _requeue(self, task: Task, reason: str) -> None:
        if task.worker and task.worker in self.workers:
            w = self.workers[task.worker]
            if w.busy_with == task.id:
                w.busy_with = None
        if task.state == State.CANCELLED:  # arrêtée : rien à relancer
            return
        job = self.jobs[task.job_id]
        if task.attempts >= self.max_attempts:
            self._fail_job(job, f"abandon après {task.attempts} essais ({reason})")
            return
        task.last_worker = task.worker or task.last_worker
        task.state, task.worker, task.leased_at, task.progress = State.QUEUED, None, None, None
        task.active_at = None
        task.preview = None
        job.error = reason  # dernier incident, informatif
        if task not in self.ready:
            self.ready.append(task)

    def cancel(self, job_id: str) -> bool:
        """Arrête un job : ses tâches en attente sont retirées ; une tâche en cours est
        abandonnée par son worker à sa prochaine étape. Renvoie False s'il était fini."""
        job = self.job(job_id)
        if job.state not in (State.QUEUED, State.RUNNING):
            return False
        job.state, job.finished_at = State.CANCELLED, self.clock()
        job.error = "arrêté"
        for t in job.tasks:
            if t.state in (State.QUEUED, State.RUNNING):
                t.state, t.preview = State.CANCELLED, None
            if t in self.ready:
                self.ready.remove(t)
        job.finished.set()
        self._job_ended(job)
        self._dispatch()
        return True

    def _fail_job(self, job: Job, error: str) -> None:
        job.state, job.error, job.finished_at = State.FAILED, error, self.clock()
        for t in job.tasks:
            if t.state in (State.QUEUED, State.RUNNING):
                t.state = State.FAILED
            if t in self.ready:
                self.ready.remove(t)
        job.finished.set()
        self._job_ended(job)

    # --- Répartition ------------------------------------------------------------

    def _dispatch(self) -> None:
        now = self.clock()
        available_at: dict[str, float] = {}
        for name, w in self.workers.items():
            held = self.hold_reason(w.reg.host) is not None
            if held or not self.alive(w) or w.paused or name in self.disabled:
                continue
            if w.waiting:
                available_at[name] = now
            elif w.busy_with:
                busy = self.tasks[w.busy_with]
                end = (busy.leased_at or now) + w.estimate(busy.kind)
                available_at[name] = max(end, now + 0.2)  # en retard : bientôt libre ?
            else:
                available_at[name] = now + 0.5  # entre deux appels (envoi d'un résultat)
        model_at = {n: self.workers[n].reg.model for n in available_at}

        ready_ids = {t.id for t in self.ready}
        pending = sorted(
            (j for j in self.jobs.values() if j.state in (State.QUEUED, State.RUNNING)),
            key=lambda j: j.created_at,
        )
        for job in pending:
            # Où en est le job : fin prévue de la dernière étape commencée, et machine.
            prev_end, prev_worker, remaining = now, None, []
            for task in job.tasks:
                if task.state == State.DONE:
                    prev_end, prev_worker = now, task.worker
                elif task.state == State.RUNNING:
                    w = self.workers.get(task.worker)
                    est = w.estimate(task.kind) if w else DEFAULT_ESTIMATES[task.kind]
                    prev_end, prev_worker = max((task.leased_at or now) + est, now), task.worker
                elif task.state == State.QUEUED:
                    remaining.append(task)
            if not remaining:
                continue

            if prev_worker is not None:
                # Job commencé : il reste sur sa machine (affinité). Le renvoyer vers
                # le worker le plus rapide pour l'étape suivante le fait attendre une
                # machine occupée, qui reste ensuite inactive en attendant ce job.
                options = [self._plan_chain(job, remaining, available_at, model_at,
                                            prev_end, prev_worker, prefer=prev_worker)]
            else:
                # Job à démarrer : tout sur un même worker, ou étape par étape (utile
                # quand aucun worker n'a tous les rôles). Le plus tôt terminé l'emporte.
                options = [self._plan_chain(job, remaining, available_at, model_at, prev_end,
                                            None, prefer=name) for name in available_at]
                options.append(self._plan_chain(job, remaining, available_at, model_at,
                                                prev_end, None))
            # Le plus d'étapes planifiables (un worker manque peut-être pour la fin),
            # puis la fin prévue la plus tôt, puis un premier worker déjà en attente.
            options = [o for o in options if o[2]]
            if not options:
                continue  # personne pour l'étape suivante : le job attend
            end, avail, steps, models = min(options, key=lambda o: (
                -len(o[2]), round(o[0], 6), not self.workers[o[2][0][1]].waiting,
            ))
            available_at.update(avail)
            model_at.update(models)
            task, name, start = steps[0]
            w = self.workers[name]
            if task.id in ready_ids and w.waiting and start <= now:
                self._assign(task, w, now)

    def _plan_chain(self, job, tasks, available_at, model_at, prev_end, prev_worker,
                    prefer=None):
        """Simule les étapes restantes d'un job, sur `prefer` quand il a le rôle, sinon
        sur le worker qui finit le plus tôt. S'arrête à la première étape sans worker.
        Renvoie (fin prévue, disponibilités mises à jour, [(tâche, worker, début)])."""
        avail = dict(available_at)
        models = dict(model_at)  # modèle chargé sur chaque worker au fil du plan
        wanted = job.request.model
        loras = {spec.name for spec in job.request.loras}
        req = job.request
        steps = []
        for task in tasks:
            uses_model = runs_model(req, task.kind)
            capable = [
                n for n in avail
                if task.kind in self.workers[n].reg.roles
                and (not uses_model or wanted in self.workers[n].models)
                # Les étapes qui appliquent les LoRA en demandent les fichiers.
                and (not uses_loras(req, task.kind) or loras <= set(self.workers[n].reg.loras))
                # Les étapes qui encodent un prompt demandent l'encodeur choisi.
                and (not uses_text_encoder(req, task.kind)
                     or self.workers[n].has_text_encoder(wanted, req.text_encoder))
            ]
            # Une tâche ratée va de préférence à un autre worker capable.
            capable = [n for n in capable if n not in task.failed_on] or capable
            if prefer in capable:
                capable = [prefer]
            if not capable:
                break

            def finish(n, task=task, prev_end=prev_end, prev_worker=prev_worker,
                       uses_model=uses_model):
                move = TRANSFER_S if self._remote(prev_worker, n) else 0.0
                start = max(avail[n], prev_end)
                # Changer de modèle coûte un rechargement : on l'évite tant que possible.
                switch = self.workers[n].reg.switch_s \
                    if uses_model and models[n] != wanted else 0.0
                return start + move + switch + self.workers[n].estimate(task.kind), start

            # Fin prévue la plus tôt ; à égalité, un worker déjà en attente.
            best = min(capable, key=lambda n: (finish(n)[0], not self.workers[n].waiting))
            end, start = finish(best)
            avail[best] = end
            if uses_model:
                models[best] = wanted
            steps.append((task, best, start))
            prev_end, prev_worker = end, best
        return prev_end, avail, steps, models

    def _remote(self, a: str | None, b: str) -> bool:
        """Changer de worker entre deux étapes passe-t-il par le réseau ?"""
        if a is None or a == b:
            return False
        wa, wb = self.workers.get(a), self.workers.get(b)
        if wa is None or wb is None:
            return True
        return not wa.reg.host or wa.reg.host != wb.reg.host

    def _assign(self, task: Task, w: WorkerState, now: float) -> None:
        self.ready.remove(task)
        task.state, task.worker = State.RUNNING, w.reg.name
        task.attempts += 1
        task.leased_at = task.active_at = now
        w.busy_with = task.id
        self.jobs[task.job_id].state = State.RUNNING
        w.waiter.set_result(task)

    # --- Entretien --------------------------------------------------------------

    def reap(self, every_s: float | None = None) -> None:
        """Workers silencieux, tâches trop longues, jobs expirés.

        `every_s` : intervalle prévu entre deux appels. Si le coordinateur a été figé
        plus longtemps (processus bloqué par un long calcul du worker local, mémoire
        saturée…), il n'a rien pu entendre pendant ce temps : les délais des workers
        et des tâches sont prolongés d'autant au lieu de les déclarer perdus."""
        now = self.clock()
        if every_s is not None:
            if self._reaped_at is not None:
                frozen = now - self._reaped_at - every_s
                if frozen > max(2.0, every_s):
                    logging.getLogger("fresque").warning(
                        "coordinateur figé %.0f s : délais prolongés d'autant", frozen)
                    for w in self.workers.values():
                        w.last_seen = min(now, w.last_seen + frozen)
                    for task in self.tasks.values():
                        if task.state == State.RUNNING and task.active_at is not None:
                            task.active_at = min(now, task.active_at + frozen)
            self._reaped_at = now
        for name, w in self.workers.items():
            if w.busy_with and not self.alive(w):
                self._requeue(self.tasks[w.busy_with], f"{name} ne répond plus")
        for task in self.tasks.values():
            if (task.state == State.RUNNING
                    and now - (task.active_at or task.leased_at or now) > self.lease_timeout_s):
                self._requeue(task, f"{task.worker} : délai dépassé")
        for job_id in [j.id for j in self.jobs.values()
                       if j.finished_at and now - j.finished_at > self.job_ttl_s]:
            job = self.jobs.pop(job_id)
            for t in job.tasks:
                self.tasks.pop(t.id, None)
                if t.output_blob:
                    self.blobs.pop(t.output_blob, None)
        self._dispatch()


# --- API HTTP ---------------------------------------------------------------------


def create_app(coordinator: Coordinator | None = None, workflows_dir=None, outputs_dir=None,
               inputs_dir=None, settings_file=None, update_root=None, training_dir=None,
               config_path=None):
    """Application HTTP : API du coordinateur, de l'éditeur, et page web de l'éditeur.
    `workflows_dir` : dossier des workflows enregistrés (défaut : ./workflows).
    `outputs_dir` : dossier où les images sont enregistrées (défaut : aucun).
    `inputs_dir` : dossier des images envoyées (références ; défaut : ./inputs)."""
    from typing import Annotated

    from fastapi import Body, FastAPI, HTTPException, Query, Request, Response
    from fastapi.responses import JSONResponse

    from fresque import __version__
    from fresque.protocol import META_HEADER

    coord = coordinator or Coordinator(settings_file=settings_file)
    if outputs_dir is not None:
        coord.outputs_dir = outputs_dir

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async def reaper():
            while True:
                await asyncio.sleep(1.0)
                coord.reap(every_s=1.0)

        task = asyncio.create_task(reaper())
        yield
        task.cancel()

    app = FastAPI(
        title="Fresque",
        version=__version__,
        description="Génération d'images distribuée : coordinateur et API.",
        lifespan=lifespan,
    )
    app.state.coordinator = coord

    @app.exception_handler(CoordinatorError)
    async def _error(_, exc: CoordinatorError):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    @app.get("/health", tags=["service"])
    def health():
        return {"status": "ok", "version": __version__}

    # Clients
    @app.post(f"{API_PREFIX}/jobs", response_model=JobView, status_code=201, tags=["jobs"],
              summary="Demander une génération")
    def submit(request: GenerateRequest):
        return coord.view(coord.submit(request))

    @app.get(f"{API_PREFIX}/jobs", response_model=list[JobView], tags=["jobs"])
    def list_jobs(limit: int = Query(50, ge=1, le=500)):
        jobs = sorted(coord.jobs.values(), key=lambda j: j.created_at, reverse=True)
        return [coord.view(j) for j in jobs[:limit]]

    @app.get(f"{API_PREFIX}/jobs/{{job_id}}", response_model=JobView, tags=["jobs"],
             summary="État d'une génération (wait > 0 : attendre la fin)")
    async def get_job(job_id: str, wait: float = Query(0, ge=0, le=120)):
        job = coord.job(job_id)
        if wait and job.state not in (State.DONE, State.FAILED):
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(job.finished.wait(), wait)
        return coord.view(job)

    @app.post(f"{API_PREFIX}/jobs/{{job_id}}/cancel", response_model=JobView, tags=["jobs"],
              summary="Arrêter un job (en attente ou en cours)")
    def cancel_job(job_id: str):
        coord.cancel(job_id)
        return coord.view(coord.job(job_id))

    @app.get(f"{API_PREFIX}/jobs/{{job_id}}/image", tags=["jobs"],
             response_class=Response, responses={200: {"content": {"image/png": {}}}})
    def get_image(job_id: str, step: StepKind | None = None):
        return Response(coord.image(job_id, step), media_type="image/png")

    @app.get(f"{API_PREFIX}/jobs/{{job_id}}/model", tags=["jobs"],
             response_class=Response,
             responses={200: {"content": {"model/gltf-binary": {}}}})
    def get_model(job_id: str):
        return Response(coord.model(job_id), media_type="model/gltf-binary",
                        headers={"Content-Disposition":
                                 f'inline; filename="fresque_{job_id}.glb"'})

    # Workers
    @app.get(f"{API_PREFIX}/workers", response_model=list[WorkerView], tags=["workers"])
    def list_workers():
        return coord.worker_views()

    @app.post(f"{API_PREFIX}/workers", status_code=204, tags=["workers"])
    def register(reg: WorkerRegistration):
        coord.register(reg)

    @app.post(f"{API_PREFIX}/workers/{{name}}/heartbeat", response_model=HeartbeatReply,
              tags=["workers"])
    def heartbeat(name: str, hb: Heartbeat):
        return coord.heartbeat(name, hb)

    @app.post(f"{API_PREFIX}/workers/{{name}}/metrics", status_code=204, tags=["workers"],
              summary="Charge de la machine (CPU, RAM, GPU, VRAM)")
    def metrics(name: str, m: Metrics):
        coord.metrics(name, m)

    @app.put(f"{API_PREFIX}/workers/{{name}}/enabled", tags=["workers"],
             summary="Activer ou désactiver un worker (et ses voies)")
    def set_enabled(name: str, enabled: Annotated[bool, Body(embed=True)]):
        return {"workers": coord.set_enabled(name, enabled), "enabled": enabled}

    @app.post(f"{API_PREFIX}/workers/{{name}}/lease", tags=["workers"],
              response_model=TaskAssignment, responses={204: {"description": "rien à faire"}})
    async def lease(name: str, wait: float = Query(25, ge=0, le=60)):
        task = await coord.lease(name, wait)
        if task is None:
            return Response(status_code=204)
        return coord.assignment(task)

    @app.get(f"{API_PREFIX}/blobs/{{blob_id}}", tags=["workers"], response_class=Response)
    def get_blob(blob_id: str):
        return Response(coord.blob(blob_id), media_type="application/octet-stream")

    @app.post(f"{API_PREFIX}/tasks/{{task_id}}/complete", status_code=204, tags=["workers"])
    async def complete(task_id: str, request: Request, worker: str = Query(...)):
        import json

        meta = json.loads(request.headers.get(META_HEADER, "{}"))
        data = await request.body()
        if not data:
            raise HTTPException(400, "résultat vide")
        coord.complete(worker, task_id, data, meta.get("duration_s"))

    @app.post(f"{API_PREFIX}/tasks/{{task_id}}/fail", status_code=204, tags=["workers"])
    def fail(task_id: str, failure: TaskFailure, worker: str = Query(...)):
        coord.fail(worker, task_id, failure)

    @app.post(f"{API_PREFIX}/tasks/{{task_id}}/progress", status_code=204, tags=["workers"],
              summary="Avancement d'une étape (corps facultatif : aperçu JPEG)")
    async def progress(task_id: str, request: Request,
                       value: float = Query(..., ge=0, le=1), worker: str = Query(...)):
        preview = await request.body()
        if len(preview) > 2 * 2**20:
            raise HTTPException(413, "aperçu trop lourd")
        coord.progress(worker, task_id, value, preview or None)

    @app.get(f"{API_PREFIX}/tasks/{{task_id}}/preview", tags=["jobs"], response_class=Response,
             responses={200: {"content": {"image/jpeg": {}}}})
    def get_preview(task_id: str):
        return Response(coord.preview(task_id), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    _add_editor_routes(app, coord, workflows_dir, inputs_dir)
    _add_update_routes(app, update_root)
    _add_hold_routes(app, coord)
    _add_machine_routes(app, coord, training_dir, config_path)
    return app


def _add_machine_routes(app, coord: Coordinator, training_dir, config_path):
    """Machines (vue, agents des autres machines, transferts) et entraînement de LoRA."""
    from fresque.machines import Agents, Transfers, add_machine_routes

    agents, transfers = Agents(), Transfers()
    app.state.agents, app.state.transfers = agents, transfers
    if training_dir is not None:
        from fresque.training.api import add_training_routes

        add_training_routes(app, coord, Path(training_dir), config_path, agents, transfers)

    def trainings() -> dict[str, dict]:
        jobs = getattr(app.state, "training", None)
        if jobs is None:
            return {}
        out = {j.host: {"project": j.project, "action": j.action}
               for j in jobs.remote.active()}
        if jobs.running():
            out[coord.host] = {"project": jobs.project, "action": jobs.action}
        return out

    cache: dict = {"at": -1e9, "value": None}

    def roots() -> list[Path]:
        from fresque.config import load_config

        cfg = load_config(config_path)
        return [cfg.models_path, *cfg.models_extra_paths]

    def local_requirements() -> dict | None:
        if training_dir is None:
            return None
        if time.monotonic() - cache["at"] > 30:
            from fresque.training.trainer import requirements

            try:
                cache["value"] = requirements(roots())
            except Exception as exc:
                cache["value"] = {"ready": False, "items": [], "error": str(exc)}
            cache["at"] = time.monotonic()
        return cache["value"]

    def copy_sources():
        from fresque.training.trainer import requirement_files

        return requirement_files(roots())

    add_machine_routes(app, coord, agents, transfers, trainings=trainings,
                       local_requirements=local_requirements, copy_sources=copy_sources)


def _add_hold_routes(app, coord: Coordinator):
    from fastapi import Body

    @app.post(f"{API_PREFIX}/gpu/hold", tags=["application"],
              summary="Réserver le GPU (les workers se mettent en pause et rendent la VRAM)")
    def hold(reason: str = Body("GPU réservé", embed=True),
             seconds: float = Body(60.0, embed=True, ge=5, le=3600),
             host: str | None = Body(None, embed=True, max_length=200)):
        """À renouveler avant l'échéance ; renvoie l'état des workers concernés (en pause
        ou non). `host` : seulement les workers de cette machine (les autres continuent
        de générer) ; absent : toutes les machines."""
        coord.set_hold(reason, seconds, host)
        return {"hold": reason, "host": host, "workers": [
            {"name": w.name, "alive": w.alive, "paused": w.paused,
             "busy": w.busy_with is not None}
            for w in coord.worker_views() if not host or w.host == host]}

    @app.delete(f"{API_PREFIX}/gpu/hold", status_code=204, tags=["application"],
                summary="Lever la réservation du GPU")
    def release(host: str | None = None):
        coord.clear_hold(host)


def _add_update_routes(app, root, exit_after_s: float = 1.0, exit=None):
    """Mise à jour depuis GitHub : état (`GET`), et demande (`POST`) qui arrête
    l'application pour que le lanceur installe puis relance. `root` : dossier de
    l'installation ; None désactive la vérification (`update.check: false`)."""
    import os
    import threading

    from fastapi import HTTPException

    from fresque import __version__
    from fresque.update import RESTART_CODE, UpdateError, Updater

    updater = root if isinstance(root, Updater) or root is None else Updater(root)
    exit = exit or os._exit

    @app.get(f"{API_PREFIX}/update", tags=["application"],
             summary="Nouvelle version disponible sur GitHub ?")
    def update_status(force: bool = False):
        if updater is None:
            return {"current": __version__, "available": False, "disabled": True}
        status = dict(updater.check(force=force))
        # Installation en un clic : seulement si un lanceur relance l'application.
        status["launcher"] = os.environ.get("FRESQUE_LAUNCHER") == "1"
        return status

    @app.post(f"{API_PREFIX}/update", status_code=202, tags=["application"],
              summary="Installer la dernière version (arrête puis relance l'application)")
    def update_apply():
        if updater is None:
            raise HTTPException(409, "vérification des mises à jour désactivée")
        status = updater.check()
        if not status.get("available"):
            raise HTTPException(409, "aucune nouvelle version")
        if os.environ.get("FRESQUE_LAUNCHER") != "1":
            raise HTTPException(409, "lancer Fresque avec Fresque.bat pour une mise à jour "
                                     "automatique, ou utiliser « fresque update --apply »")
        try:
            updater.request(status["tag"])
        except UpdateError as exc:
            raise HTTPException(409, str(exc)) from None
        log = logging.getLogger("fresque")
        log.info("mise à jour vers %s demandée : arrêt puis relance", status["tag"])
        threading.Timer(exit_after_s, exit, args=(RESTART_CODE,)).start()
        return {"tag": status["tag"], "restarting": True}


def _add_editor_routes(app, coord: Coordinator, workflows_dir, inputs_dir=None):
    """Éditeur graphique : schéma des nœuds, exécutions, workflows enregistrés, page web."""
    from pathlib import Path
    from typing import Annotated

    from fastapi import Body, HTTPException, Query, Request, Response
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles

    from fresque import nodes
    from fresque.gallery import Gallery
    from fresque.uploads import UploadError, UploadStore
    from fresque.workflow import (
        CompileError,
        RunQueueView,
        Runs,
        RunView,
        Workflow,
        WorkflowStore,
    )

    gallery = Gallery(Path(coord.outputs_dir)) if coord.outputs_dir is not None else None
    uploads = UploadStore(Path(inputs_dir or "inputs"))
    app.state.uploads = uploads
    runs = Runs(coord, uploads)
    store = WorkflowStore(Path(workflows_dir or "workflows"))
    app.state.runs, app.state.workflows = runs, store
    web = Path(__file__).parent / "web"

    @app.post(f"{API_PREFIX}/nodes/rescan", tags=["éditeur"],
              summary="Relire les modèles et LoRA de toutes les machines, puis le schéma")
    async def rescan_nodes(timeout_s: float = 12.0):
        # Chaque worker relit ses dossiers à son prochain battement de cœur (quelques
        # secondes). Une machine qui ne répond pas à temps (ancienne version de Fresque)
        # garde sa dernière liste connue.
        epoch = coord.request_rescan()
        deadline = time.monotonic() + max(0.0, min(timeout_s, 30.0))
        while coord.rescan_pending(epoch) and time.monotonic() < deadline:
            await asyncio.sleep(0.2)
        schema = node_schema()
        schema["late"] = coord.rescan_pending(epoch)
        return schema

    @app.get(f"{API_PREFIX}/nodes", tags=["éditeur"], summary="Schéma des nœuds disponibles")
    def node_schema():
        served = sorted({m for w in coord.workers.values() if coord.alive(w) for m in w.models})
        served_loras = sorted({x for w in coord.workers.values() if coord.alive(w)
                               for x in w.reg.loras})
        flux3_loras = {x for w in coord.workers.values() if coord.alive(w)
                       for x in w.reg.flux3_loras}
        upscalers = sorted({x for w in coord.workers.values() if coord.alive(w)
                            for x in w.reg.upscalers})
        encoders = coord.text_encoders()
        return nodes.schema({"models": served or [nodes.DEFAULT_MODEL],
                             "text_encoders": sorted({n for names in encoders.values()
                                                      for n in names}),
                             "loras": [x for x in served_loras if x not in flux3_loras],
                             "loras_flux3": [x for x in served_loras if x in flux3_loras],
                             "inputs": [u["id"] for u in uploads.list()],
                             "upscalers": [nodes.AUTO_UPSCALER, *upscalers]},
                            {"text_encoders": encoders})

    @app.post(f"{API_PREFIX}/runs", response_model=RunView, status_code=201, tags=["éditeur"],
              summary="Lancer un workflow (format d'exécution)")
    def run_workflow(workflow: Workflow):
        try:
            return runs.view(runs.submit(workflow))
        except CompileError as exc:
            return JSONResponse({"detail": str(exc), "node": exc.node}, status_code=422)

    @app.post(f"{API_PREFIX}/runs/{{run_id}}/cancel", response_model=RunView,
              tags=["éditeur"], summary="Arrêter une exécution (toutes ses images)")
    def cancel_run(run_id: str):
        run = runs.get(run_id)
        runs.cancel(run)  # en attente : retiré de la file ; en cours : arrêté
        return runs.view(run)

    @app.get(f"{API_PREFIX}/runs", response_model=RunQueueView, tags=["éditeur"],
             summary="File des lancements : en cours et en attente")
    def run_queue():
        return runs.queue_view()

    @app.post(f"{API_PREFIX}/runs/clear", tags=["éditeur"],
              summary="Vider la file : retirer les lancements en attente")
    def clear_runs():
        return {"cancelled": runs.clear_queue()}

    @app.post(f"{API_PREFIX}/jobs/cancel", tags=["jobs"],
              summary="Arrêter tous les jobs en attente ou en cours (et vider la file)")
    def cancel_all():
        runs.clear_queue()
        stopped = [j.id for j in list(coord.jobs.values()) if coord.cancel(j.id)]
        return {"cancelled": len(stopped)}

    @app.get(f"{API_PREFIX}/runs/{{run_id}}", response_model=RunView, tags=["éditeur"])
    def get_run(run_id: str):
        return runs.view(runs.get(run_id))

    @app.get(f"{API_PREFIX}/workflows", tags=["éditeur"], summary="Workflows enregistrés")
    def list_workflows():
        return store.list()

    @app.get(f"{API_PREFIX}/workflows/{{name}}", tags=["éditeur"])
    def load_workflow(name: str):
        try:
            return store.load(name)
        except FileNotFoundError:
            raise HTTPException(404, f"workflow inconnu : {name}") from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.put(f"{API_PREFIX}/workflows/{{name}}", status_code=204, tags=["éditeur"])
    def save_workflow(name: str, graph: Annotated[dict, Body()]):
        try:
            store.save(name, graph)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.delete(f"{API_PREFIX}/workflows/{{name}}", status_code=204, tags=["éditeur"])
    def delete_workflow(name: str):
        try:
            store.delete(name)
        except FileNotFoundError:
            raise HTTPException(404, f"workflow inconnu : {name}") from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.post(f"{API_PREFIX}/uploads", status_code=201, tags=["images"],
              summary="Envoyer une image (corps : le fichier ; ?name= nom d'origine)")
    async def upload(request: Request, name: str = Query("image", max_length=200)):
        try:
            return uploads.save(await request.body(), name)
        except UploadError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.post(f"{API_PREFIX}/uploads/from-output", status_code=201, tags=["images"],
              summary="Réutiliser une image produite comme référence")
    def upload_from_output(path: str = Query(..., max_length=300)):
        if coord.outputs_dir is None:
            raise HTTPException(404, "aucun dossier d'images")
        root = Path(coord.outputs_dir).resolve()
        source = (root / path).resolve()
        if not source.is_relative_to(root) or not source.is_file():
            raise HTTPException(404, f"image inconnue : {path}")
        try:
            return uploads.save(source.read_bytes(), source.name)
        except UploadError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.get(f"{API_PREFIX}/uploads", tags=["images"], summary="Images envoyées")
    def list_uploads():
        return uploads.list()

    @app.get(f"{API_PREFIX}/uploads/{{image_id}}", tags=["images"], response_class=FileResponse)
    def get_upload(image_id: str):
        try:
            return FileResponse(uploads.path(image_id))
        except (UploadError, FileNotFoundError):
            raise HTTPException(404, f"image inconnue : {image_id}") from None

    @app.get(f"{API_PREFIX}/outputs", tags=["éditeur"], summary="Dernières images enregistrées")
    def list_outputs(response: Response, limit: int = Query(24, ge=1, le=200),
                     offset: int = Query(0, ge=0), q: str = Query("", max_length=200)):
        """Images les plus récentes d'abord, avec leurs paramètres de génération ;
        `q` cherche dans le prompt et le nom. Total dans l'en-tête X-Total-Count."""
        if gallery is None:
            response.headers["X-Total-Count"] = "0"
            return []
        items, total = gallery.list(limit, offset, q)
        response.headers["X-Total-Count"] = str(total)
        return items

    @app.get("/", include_in_schema=False)
    def index():
        # Adresses des scripts et styles marquées de leur date de modification : un
        # navigateur qui garde une ancienne version en cache charge la nouvelle.
        from fastapi.responses import HTMLResponse

        html = (web / "index.html").read_text(encoding="utf-8")
        for asset in ("app.css", "app.js", "viewer3d.js", "training.js"):
            stamp = int((web / asset).stat().st_mtime)
            html = html.replace(f"/ui/{asset}\"", f"/ui/{asset}?v={stamp}\"")
        return HTMLResponse(html, headers={"Cache-Control": "no-cache"})

    if coord.outputs_dir is not None:
        app.mount("/outputs", StaticFiles(directory=coord.outputs_dir, check_dir=False),
                  name="outputs")

    app.mount("/ui", StaticFiles(directory=web), name="ui")

    @app.middleware("http")
    async def revalidate_ui(request: Request, call_next):
        # Page et scripts de l'éditeur : toujours revalidés (ETag), pour qu'une mise à
        # jour de l'application soit prise en compte sans vider le cache du navigateur.
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/ui/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

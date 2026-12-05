"""Coordinateur : file de tâches, registre des workers, répartition, API HTTP.

Une génération (job) se découpe en trois tâches enchaînées : encode → denoise →
decode. Les workers viennent chercher du travail (attente longue sur `lease`) pour
les rôles qu'ils savent tenir ; les résultats intermédiaires (embeddings, latents)
transitent par le coordinateur sous forme d'octets opaques (safetensors).

Répartition (planificateur v2) : ordonnancement par liste. Pour chaque tâche prête,
dans l'ordre d'arrivée, on retient le worker qui la *terminerait* le plus tôt,
compte tenu de son occupation actuelle et des tâches déjà prévues pour lui dans
ce passage. Si c'est un worker en attente, la tâche lui est remise ; s'il est
occupé, la tâche l'attend (un worker lent mais libre ne la prend que si c'est
réellement plus rapide). Un worker qui ne donne plus signe de vie voit ses tâches
remises en file : c'est le repli automatique.

Ce module ne dépend pas de PyTorch.
"""

# Pas de `from __future__ import annotations` : FastAPI doit pouvoir résoudre les
# annotations des routes, dont certains types sont importés dans `create_app`.
import asyncio
import contextlib
import time
import uuid
from dataclasses import dataclass, field

from fresque.protocol import (
    API_PREFIX,
    STEP_ORDER,
    GenerateRequest,
    Heartbeat,
    JobView,
    State,
    StepKind,
    TaskAssignment,
    TaskFailure,
    TaskView,
    WorkerRegistration,
    WorkerView,
    output_blob_id,
)

# Durées par défaut tant qu'un worker n'a rien mesuré (s).
DEFAULT_ESTIMATES = {StepKind.ENCODE: 2.0, StepKind.DENOISE: 5.0, StepKind.DECODE: 1.0}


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
    duration_s: float | None = None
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
    ):
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.lease_timeout_s = lease_timeout_s
        self.max_attempts = max_attempts
        self.job_ttl_s = job_ttl_s
        self.clock = clock
        self.jobs: dict[str, Job] = {}
        self.tasks: dict[str, Task] = {}
        self.workers: dict[str, WorkerState] = {}
        self.blobs: dict[str, bytes] = {}
        self.ready: list[Task] = []

    # --- Jobs -------------------------------------------------------------------

    def submit(self, request: GenerateRequest) -> Job:
        job_id = uuid.uuid4().hex[:12]
        tasks = [Task(f"{job_id}-{k.value}", job_id, k) for k in STEP_ORDER]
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
                         duration_s=t.duration_s)
                for t in job.tasks
            ],
            created_at=job.created_at,
            finished_at=job.finished_at,
            error=job.error,
            image_url=f"{API_PREFIX}/jobs/{job.id}/image" if job.state == State.DONE else None,
        )

    def image(self, job_id: str) -> bytes:
        job = self.job(job_id)
        if job.state != State.DONE:
            raise CoordinatorError(409, f"job {job_id} pas terminé ({job.state})")
        return self.blobs[job.tasks[-1].output_blob]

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

    def heartbeat(self, name: str, hb: Heartbeat) -> None:
        w = self._worker(name)
        w.paused, w.pause_reason = hb.paused, hb.pause_reason
        if hb.estimates:
            w.reg.estimates.update(hb.estimates)
        self._dispatch()

    def alive(self, w: WorkerState) -> bool:
        return self.clock() - w.last_seen <= self.heartbeat_timeout_s

    def worker_views(self) -> list[WorkerView]:
        now = self.clock()
        return [
            WorkerView(
                **w.reg.model_dump(), alive=self.alive(w), paused=w.paused,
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
        if task is None or task.state != State.RUNNING or task.worker != name:
            raise CoordinatorError(409, f"la tâche {task_id} n'est pas attribuée à {name}")
        return w, task

    def complete(self, name: str, task_id: str, data: bytes, duration_s: float | None) -> None:
        w, task = self._running_task(name, task_id)
        job = self.jobs[task.job_id]
        task.state, task.duration_s = State.DONE, duration_s
        task.output_blob = output_blob_id(task.id)
        self.blobs[task.output_blob] = data
        w.busy_with, w.completed = None, w.completed + 1
        index = STEP_ORDER.index(task.kind)
        if index + 1 < len(job.tasks):
            nxt = job.tasks[index + 1]
            nxt.input_blob = task.output_blob
            self.ready.append(nxt)
        else:
            job.state, job.finished_at = State.DONE, self.clock()
            for t in job.tasks[:-1]:  # les intermédiaires ne servent plus
                self.blobs.pop(t.output_blob, None)
            job.finished.set()
        self._dispatch()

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
        job = self.jobs[task.job_id]
        if task.attempts >= self.max_attempts:
            self._fail_job(job, f"abandon après {task.attempts} essais ({reason})")
            return
        task.state, task.worker, task.leased_at = State.QUEUED, None, None
        job.error = reason  # dernier incident, informatif
        if task not in self.ready:
            self.ready.append(task)

    def _fail_job(self, job: Job, error: str) -> None:
        job.state, job.error, job.finished_at = State.FAILED, error, self.clock()
        for t in job.tasks:
            if t.state in (State.QUEUED, State.RUNNING):
                t.state = State.FAILED
            if t in self.ready:
                self.ready.remove(t)
        job.finished.set()

    # --- Répartition ------------------------------------------------------------

    def _dispatch(self) -> None:
        now = self.clock()
        available_at: dict[str, float] = {}
        for name, w in self.workers.items():
            if not self.alive(w) or w.paused:
                continue
            if w.waiting:
                available_at[name] = now
            elif w.busy_with:
                busy = self.tasks[w.busy_with]
                end = (busy.leased_at or now) + w.estimate(busy.kind)
                available_at[name] = max(end, now + 0.2)  # en retard : bientôt libre ?
            else:
                available_at[name] = now + 0.5  # entre deux appels (envoi d'un résultat)

        self.ready.sort(key=lambda t: self.jobs[t.job_id].created_at)
        for task in list(self.ready):
            model = self.jobs[task.job_id].request.model
            capable = [
                n for n in available_at
                if task.kind in self.workers[n].reg.roles and self.workers[n].reg.model == model
            ]
            # Une tâche ratée va de préférence à un autre worker capable.
            others = [n for n in capable if n not in task.failed_on]
            capable = others or capable
            if not capable:
                continue
            # Fin prévue la plus tôt ; à égalité, un worker déjà en attente.
            best = min(capable, key=lambda n: (
                available_at[n] + self.workers[n].estimate(task.kind),
                not self.workers[n].waiting,
            ))
            w = self.workers[best]
            available_at[best] += w.estimate(task.kind)
            if w.waiting:
                self.ready.remove(task)
                task.state, task.worker = State.RUNNING, best
                task.attempts += 1
                task.leased_at = now
                w.busy_with = task.id
                job = self.jobs[task.job_id]
                job.state = State.RUNNING
                w.waiter.set_result(task)

    # --- Entretien --------------------------------------------------------------

    def reap(self) -> None:
        """Workers silencieux, tâches trop longues, jobs expirés."""
        now = self.clock()
        for name, w in self.workers.items():
            if w.busy_with and not self.alive(w):
                self._requeue(self.tasks[w.busy_with], f"{name} ne répond plus")
        for task in self.tasks.values():
            if task.state == State.RUNNING and now - (task.leased_at or now) > self.lease_timeout_s:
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


def create_app(coordinator: Coordinator | None = None):
    from fastapi import FastAPI, HTTPException, Query, Request, Response
    from fastapi.responses import JSONResponse

    from fresque import __version__
    from fresque.protocol import META_HEADER

    coord = coordinator or Coordinator()

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async def reaper():
            while True:
                await asyncio.sleep(1.0)
                coord.reap()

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

    @app.get(f"{API_PREFIX}/jobs/{{job_id}}/image", tags=["jobs"],
             response_class=Response, responses={200: {"content": {"image/png": {}}}})
    def get_image(job_id: str):
        return Response(coord.image(job_id), media_type="image/png")

    # Workers
    @app.get(f"{API_PREFIX}/workers", response_model=list[WorkerView], tags=["workers"])
    def list_workers():
        return coord.worker_views()

    @app.post(f"{API_PREFIX}/workers", status_code=204, tags=["workers"])
    def register(reg: WorkerRegistration):
        coord.register(reg)

    @app.post(f"{API_PREFIX}/workers/{{name}}/heartbeat", status_code=204, tags=["workers"])
    def heartbeat(name: str, hb: Heartbeat):
        coord.heartbeat(name, hb)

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

    return app

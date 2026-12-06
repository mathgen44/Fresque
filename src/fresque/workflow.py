"""Workflows : format d'exécution, compilation en jobs, suivi par nœud, stockage.

Deux formats, comme dans ComfyUI :
  - le *graphe de l'éditeur* (positions, liens, apparence), enregistré tel quel dans
    `workflows/<nom>.json` et versionnable ;
  - le *format d'exécution* (`Workflow`) : nœuds, valeurs des widgets et connexions,
    validé ici. L'éditeur le produit à chaque lancement ; un script peut l'envoyer
    directement à `POST /v1/runs`.

Ce module ne dépend pas de PyTorch.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from fresque import nodes
from fresque.protocol import API_PREFIX, State, StepKind

# --- Format d'exécution -------------------------------------------------------------


class NodeInput(BaseModel):
    node: str  # identifiant du nœud source
    output: str  # nom de la sortie du nœud source


class WorkflowNode(BaseModel):
    type: str
    widgets: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, NodeInput] = Field(default_factory=dict)


class Workflow(BaseModel):
    nodes: dict[str, WorkflowNode]


class CompileError(Exception):
    def __init__(self, message: str, node: str | None = None):
        super().__init__(message)
        self.node = node


# --- Compilation -----------------------------------------------------------------------


def compile_workflow(wf: Workflow) -> dict[str, nodes.Output]:
    """Valide le graphe et évalue chaque nœud terminal. Renvoie {nœud terminal: sortie}."""
    for node_id, n in wf.nodes.items():
        spec = nodes.REGISTRY.get(n.type)
        if spec is None:
            raise CompileError(f"type de nœud inconnu : {n.type}", node_id)
        declared = {p.name: p for p in spec.inputs}
        for name, src in n.inputs.items():
            if name not in declared:
                raise CompileError(f"{spec.title} : entrée inconnue « {name} »", node_id)
            if src.node not in wf.nodes:
                raise CompileError(f"{spec.title} : « {name} » relié à un nœud absent", node_id)
            src_spec = nodes.REGISTRY.get(wf.nodes[src.node].type)
            out = next((p for p in src_spec.outputs if p.name == src.output), None) \
                if src_spec else None
            if out is None:
                raise CompileError(f"{spec.title} : sortie source « {src.output} » inconnue",
                                   node_id)
            if out.type != declared[name].type:
                raise CompileError(
                    f"{spec.title} : « {declared[name].label} » attend {declared[name].type},"
                    f" reçoit {out.type}", node_id)

    terminals = [i for i, n in wf.nodes.items() if nodes.REGISTRY[n.type].terminal]
    if not terminals:
        raise CompileError("aucun nœud « Enregistrer l'image » : rien à produire")

    cache: dict[str, Any] = {}
    visiting: set[str] = set()

    def evaluate(node_id: str):
        if node_id in cache:
            return cache[node_id]
        if node_id in visiting:
            raise CompileError("le graphe contient une boucle", node_id)
        visiting.add(node_id)
        n = wf.nodes[node_id]
        spec = nodes.REGISTRY[n.type]
        kwargs = {}
        for port in spec.inputs:
            src = n.inputs.get(port.name)
            if src is None:
                if port.optional:
                    kwargs[port.name] = None
                    continue
                raise CompileError(f"{spec.title} : entrée « {port.label} » non reliée", node_id)
            kwargs[port.name] = evaluate(src.node)[src.output]
        for w in spec.widgets:
            try:
                kwargs[w.name] = w.coerce(n.widgets.get(w.name))
            except (TypeError, ValueError) as exc:
                raise CompileError(f"{spec.title} : {exc}", node_id) from exc
        try:
            result = spec.build(node_id, **kwargs)
        except ValueError as exc:
            raise CompileError(f"{spec.title} : {exc}", node_id) from exc
        visiting.discard(node_id)
        cache[node_id] = result
        return result

    return {t: evaluate(t) for t in terminals}


# --- Exécution et suivi ------------------------------------------------------------------


class NodeStatus(BaseModel):
    state: State | None = None
    workers: list[str] = Field(default_factory=list)
    progress: float | None = None  # 0 → 1
    done: int = 0
    total: int = 0
    images: list[str] = Field(default_factory=list)
    files: list[str] = Field(default_factory=list)  # images enregistrées sur disque
    error: str | None = None
    preview: str | None = None  # aperçu de l'image en cours de débruitage
    analyses: list[dict] = Field(default_factory=list)  # analyses des visages terminées


class RunView(BaseModel):
    id: str
    state: State
    created_at: float
    jobs: list[str]
    nodes: dict[str, NodeStatus]


@dataclass
class Run:
    id: str
    created_at: float
    outputs: dict[str, nodes.Output]
    jobs: dict[str, list[str]] = field(default_factory=dict)  # nœud terminal → jobs


MAX_IMAGES_PER_RUN = 1000


class Runs:
    """Lance les workflows sur le coordinateur et en résume l'état nœud par nœud."""

    def __init__(self, coordinator, uploads=None, max_runs: int = 200):
        self.coord = coordinator
        self.uploads = uploads
        self.runs: dict[str, Run] = {}
        self.max_runs = max_runs

    def submit(self, wf: Workflow) -> Run:
        token = nodes.UPLOADS.set(self.uploads)
        try:
            outputs = compile_workflow(wf)
        finally:
            nodes.UPLOADS.reset(token)
        total = sum(len(out.requests) for out in outputs.values())
        if total > MAX_IMAGES_PER_RUN:
            raise CompileError(f"{total} images demandées : au plus {MAX_IMAGES_PER_RUN} "
                               "par lancement")
        run = Run(uuid.uuid4().hex[:12], time.time(), outputs)
        for terminal, out in outputs.items():
            run.jobs[terminal] = [self.coord.submit(req).id for req in out.requests]
        self.runs[run.id] = run
        while len(self.runs) > self.max_runs:
            self.runs.pop(next(iter(self.runs)))
        return run

    def get(self, run_id: str) -> Run:
        if run_id not in self.runs:
            from fresque.coordinator import CoordinatorError

            raise CoordinatorError(404, f"exécution inconnue : {run_id}")
        return self.runs[run_id]

    def view(self, run: Run) -> RunView:
        statuses: dict[str, NodeStatus] = {}
        all_jobs = []
        for terminal, job_ids in run.jobs.items():
            jobs = [self.coord.jobs[j] for j in job_ids if j in self.coord.jobs]
            all_jobs += jobs
            out = run.outputs[terminal]
            # Nœuds d'étape : les tâches correspondantes de chaque job.
            for kind, node_id in out.step_nodes.items():
                st = statuses.setdefault(node_id, NodeStatus())
                for job in jobs:
                    task = next((t for t in job.tasks if t.kind == kind), None)
                    if task is None:
                        continue
                    _accumulate(st, task.state, task.worker,
                                1.0 if task.state == State.DONE else task.progress)
                    if kind == StepKind.ANALYZE and job.analysis is not None:
                        st.analyses.append(job.analysis)
            # Aperçu du débruitage en cours, affiché dans le nœud terminal.
            preview = next((t for job in jobs for t in job.tasks
                            if t.kind == StepKind.DENOISE and t.state == State.RUNNING
                            and t.preview is not None), None)
            if out.batch_node:  # lot d'images : combien sont traitées
                bst = statuses.setdefault(out.batch_node, NodeStatus())
                for job in jobs:
                    _accumulate(bst, job.state, None,
                                1.0 if job.state == State.DONE else None)
            # Nœud terminal : les jobs et leurs images.
            st = statuses.setdefault(terminal, NodeStatus())
            if preview is not None:
                st.preview = f"{API_PREFIX}/tasks/{preview.id}/preview?n={preview.preview_n}"
            for job in jobs:
                _accumulate(st, job.state, None, 1.0 if job.state == State.DONE else None)
                if job.state == State.DONE:
                    st.images.append(f"{API_PREFIX}/jobs/{job.id}/image")
                    if job.file:
                        st.files.append(job.file)
                elif job.state == State.FAILED:
                    st.error = job.error
        for st in statuses.values():
            _finish(st)
        states = {j.state for j in all_jobs}
        if states <= {State.DONE}:
            state = State.DONE
        elif State.FAILED in states and not states & {State.QUEUED, State.RUNNING}:
            state = State.FAILED
        elif State.CANCELLED in states and not states & {State.QUEUED, State.RUNNING}:
            state = State.CANCELLED
        elif states & {State.RUNNING} or State.DONE in states:
            state = State.RUNNING
        else:
            state = State.QUEUED
        return RunView(id=run.id, state=state, created_at=run.created_at,
                       jobs=[j.id for j in all_jobs], nodes=statuses)


def _accumulate(st: NodeStatus, state: State, worker: str | None, progress: float | None):
    st.total += 1
    st.done += state == State.DONE
    if worker and worker not in st.workers and state == State.RUNNING:
        st.workers.insert(0, worker)
    elif worker and worker not in st.workers:
        st.workers.append(worker)
    order = [State.FAILED, State.RUNNING, State.QUEUED, State.CANCELLED, State.DONE]
    if st.state is None or order.index(state) < order.index(st.state):
        st.state = state
    st.progress = (st.progress or 0.0) + (progress or 0.0)


def _finish(st: NodeStatus):
    if st.total:
        st.progress = round((st.progress or 0.0) / st.total, 3)
    if st.state == State.FAILED and st.error is None:
        st.error = "échec"


# --- Stockage des workflows de l'éditeur ----------------------------------------------

_NAME = re.compile(r"^[\w][\w .\-]{0,79}$")


class WorkflowStore:
    """Graphes de l'éditeur enregistrés en JSON dans un dossier (un fichier par nom)."""

    def __init__(self, directory: Path):
        self.directory = directory

    def _path(self, name: str) -> Path:
        if not _NAME.match(name) or name.endswith("."):
            raise ValueError("nom invalide (lettres, chiffres, espaces, . _ -, 80 caractères)")
        return self.directory / f"{name}.json"

    def list(self) -> list[dict]:
        if not self.directory.is_dir():
            return []
        files = sorted(self.directory.glob("*.json"), key=lambda p: p.stat().st_mtime,
                       reverse=True)
        return [{"name": p.stem, "modified": p.stat().st_mtime} for p in files]

    def load(self, name: str) -> dict:
        path = self._path(name)
        if not path.is_file():
            raise FileNotFoundError(name)
        return json.loads(path.read_text(encoding="utf-8"))

    def save(self, name: str, graph: dict) -> None:
        path = self._path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(graph, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    def delete(self, name: str) -> None:
        path = self._path(name)
        if not path.is_file():
            raise FileNotFoundError(name)
        path.unlink()

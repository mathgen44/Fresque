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

import inspect
import itertools
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from fresque import nodes
from fresque.protocol import API_PREFIX, IMAGE_STEPS, State, StepKind, job_steps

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
    # Nom affiché dans la file des lancements (ex. le nom du workflow dans l'éditeur).
    label: str = Field("", max_length=200)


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
            if out.type not in declared[name].types:
                raise CompileError(
                    f"{spec.title} : « {declared[name].label} » attend {declared[name].type},"
                    f" reçoit {out.type}", node_id)

    terminals = [i for i, n in wf.nodes.items() if nodes.REGISTRY[n.type].terminal]
    if not terminals:
        raise CompileError("aucun nœud « Enregistrer l'image » (ou « Enregistrer le "
                           "modèle 3D », « Aperçu de l'image ») : rien à produire")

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
        widget_names = {w.name for w in spec.widgets}
        for port in spec.inputs:
            src = n.inputs.get(port.name)
            if src is None:
                if port.optional:
                    kwargs[port.name] = None
                    continue
                raise CompileError(f"{spec.title} : entrée « {port.label} » non reliée", node_id)
            value = evaluate(src.node)[src.output]
            if port.type == nodes.REFERENCE:
                value = nodes.as_reference(value)
            kwargs[port.name] = value
        # Entrée reliée qui porte le nom d'un widget : elle le remplace.
        linked = frozenset(name for name in widget_names
                           if name in n.inputs and n.inputs[name].node in wf.nodes)
        for w in spec.widgets:
            try:
                kwargs[w.name] = w.coerce(kwargs[w.name] if w.name in linked
                                          else n.widgets.get(w.name))
            except (TypeError, ValueError) as exc:
                raise CompileError(f"{spec.title} : {exc}", node_id) from exc
        if "linked" in inspect.signature(spec.build).parameters:
            kwargs["linked"] = linked
        try:
            result = spec.build(node_id, **kwargs)
        except ValueError as exc:
            raise CompileError(f"{spec.title} : {exc}", node_id) from exc
        visiting.discard(node_id)
        cache[node_id] = result
        return result

    def terminal(node_id: str) -> nodes.Output:
        result = evaluate(node_id)
        if not nodes.REGISTRY[wf.nodes[node_id].type].preview:
            return result
        try:
            return nodes.preview_output(result["image"])
        except ValueError as exc:
            raise CompileError(f"Aperçu de l'image : {exc}", node_id) from exc

    return {t: terminal(t) for t in terminals}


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
    preview: str | None = None  # aperçu de l'image en cours (nœud Débruitage)
    analyses: list[dict] = Field(default_factory=list)  # analyses des visages terminées
    models: list[str] = Field(default_factory=list)  # modèles 3D terminés (GLB)
    # Prompts réécrits par le pup (nœud « Encodage du prompt », option « enrichir »).
    texts: list[str] = Field(default_factory=list)


class RunView(BaseModel):
    id: str
    state: State
    created_at: float
    jobs: list[str]
    nodes: dict[str, NodeStatus]
    label: str = ""
    # Place dans la file des lancements (0 : le prochain), None une fois parti.
    position: int | None = None
    error: str | None = None
    done: int = 0  # images enregistrées terminées
    total: int = 0  # images prévues


class RunSummary(BaseModel):
    id: str
    label: str
    created_at: float
    state: State
    position: int | None = None
    done: int = 0  # images terminées
    total: int = 0


class RunQueueView(BaseModel):
    """File des lancements : celui en cours, puis ceux en attente, dans l'ordre."""

    running: list[RunSummary]
    queued: list[RunSummary]


@dataclass
class Run:
    id: str
    created_at: float
    # Générations : un nœud terminal, ou une passe intermédiaire (image produite reliée
    # à une référence sans être enregistrée par un nœud terminal).
    outputs: dict[str, nodes.Output]
    jobs: dict[str, list[str]] = field(default_factory=dict)  # génération → jobs
    # Générations lancées à chaque image terminée d'une autre (passes successives).
    followers: dict[str, list[str]] = field(default_factory=dict)
    # Générations d'où viennent les images produites d'une passe suivante, dans l'ordre
    # de ses `sources` ; images de chacune, déjà terminées (identifiants envoyés).
    upstream: dict[str, list[str]] = field(default_factory=dict)
    produced: dict[str, list[str]] = field(default_factory=dict)
    # « Aperçu de l'image » qui montre l'image d'une autre génération :
    # nœud → (génération, étape ; None : son image finale).
    mirrors: dict[str, tuple[str, StepKind | None]] = field(default_factory=dict)
    # Enregistrement d'une image intermédiaire d'une autre génération (ex. avant la
    # retouche du visage) : nœud terminal → (génération, étape).
    aliases: dict[str, tuple[str, StepKind]] = field(default_factory=dict)
    # Lot traité image après image, de bout en bout : demandes d'une première passe
    # pas encore lancées (la suivante part quand tout ce qui découle de la précédente
    # est fini).
    pending: dict[str, list] = field(default_factory=dict)
    temporary: list[str] = field(default_factory=list)  # images intermédiaires envoyées
    cancelled: bool = False
    label: str = ""
    started: bool = False  # parti de la file des lancements
    error: str | None = None  # échec au départ (avant tout job)


MAX_IMAGES_PER_RUN = 1000


class Runs:
    """Lance les workflows sur le coordinateur et en résume l'état nœud par nœud.

    Comme dans ComfyUI, les lancements forment une file : chacun est compilé (donc
    figé : prompt, graine, réglages) dès sa soumission, puis attend que le précédent
    soit fini pour envoyer ses jobs au coordinateur."""

    def __init__(self, coordinator, uploads=None, max_runs: int = 200):
        self.coord = coordinator
        self.uploads = uploads
        self.runs: dict[str, Run] = {}
        self.max_runs = max_runs
        self.queue: list[str] = []  # lancements en attente, dans l'ordre
        self.current: str | None = None  # lancement en cours
        self._starting = False  # envoi des jobs d'un lancement en cours
        self._job_stage: dict[str, tuple[str, str]] = {}  # job → (exécution, génération)
        coordinator.job_done_hooks.append(self._job_done)

    def submit(self, wf: Workflow) -> Run:
        token = nodes.UPLOADS.set(self.uploads)
        encoders = getattr(self.coord, "text_encoders", None)
        token_encoders = nodes.TEXT_ENCODERS.set(encoders() if encoders else None)
        try:
            terminals = compile_workflow(wf)
            outputs, followers, upstream, mirrors = self._stages(terminals)
        finally:
            nodes.TEXT_ENCODERS.reset(token_encoders)
            nodes.UPLOADS.reset(token)
        aliases = self._shared(outputs, followers)
        mirrors = self._unalias(mirrors, aliases, outputs)
        total = sum(self._count(key, outputs, upstream) for key in outputs
                    if key not in aliases)
        if total > MAX_IMAGES_PER_RUN:
            raise CompileError(f"{total} images demandées : au plus {MAX_IMAGES_PER_RUN} "
                               "par lancement")
        if any(out.sources for out in outputs.values()) and self.uploads is None:
            raise CompileError("images de référence indisponibles")
        run = Run(uuid.uuid4().hex[:12], time.time(), outputs, followers=followers,
                  upstream=upstream, mirrors=mirrors, aliases=aliases,
                  label=wf.label.strip())
        self.runs[run.id] = run
        run.jobs = {key: [] for key in outputs}
        self.queue.append(run.id)
        self._next()
        while len(self.runs) > self.max_runs:
            old_id = next((i for i in self.runs if i not in self.queue and i != self.current),
                          None)
            if old_id is None:
                break
            old = self.runs.pop(old_id)
            for ids in old.jobs.values():
                for job_id in ids:
                    self._job_stage.pop(job_id, None)
        return run

    def _next(self) -> None:
        """Démarre le lancement suivant de la file si aucun n'est en cours."""
        while self.current is None and self.queue:
            run = self.runs[self.queue.pop(0)]
            self.current, run.started = run.id, True
            self._starting = True
            try:
                self._start(run)
            except Exception as exc:  # un lancement qui ne part pas ne bloque pas la file
                logging.getLogger("fresque").exception("départ du lancement %s", run.id)
                run.error = str(exc) or type(exc).__name__
                for ids in run.jobs.values():
                    for job_id in ids:
                        if job_id in self.coord.jobs:
                            self.coord.cancel(job_id)
            finally:
                self._starting = False
            if not self._busy(run):
                self.current = None

    def _start(self, run: Run) -> None:
        for key, out in run.outputs.items():
            if not out.sources and key not in run.aliases:
                requests = list(out.requests)
                if key in run.followers:  # passes successives : une image à la fois
                    requests, run.pending[key] = requests[:1], requests[1:]
                for req in requests:
                    self._launch(run, key, req)

    def _busy(self, run: Run) -> bool:
        """Lancement pas fini : des jobs en cours ou des images encore à lancer."""
        return self._active(run) or (not run.cancelled and run.error is None
                                     and any(run.pending.values()))

    def cancel(self, run: Run) -> None:
        """Arrête un lancement : retiré de la file s'il attend, ses jobs arrêtés sinon."""
        run.cancelled = True  # pas de passe suivante
        if run.id in self.queue:
            self.queue.remove(run.id)
            return
        for job_ids in run.jobs.values():
            for job_id in job_ids:
                if job_id in self.coord.jobs:
                    self.coord.cancel(job_id)
        if self.current == run.id and not self._busy(run):
            self.current = None
            self._next()

    def clear_queue(self) -> int:
        """Retire tous les lancements en attente (pas celui en cours)."""
        waiting = [self.runs[i] for i in self.queue]
        self.queue.clear()
        for run in waiting:
            run.cancelled = True
        return len(waiting)

    def queue_view(self) -> RunQueueView:
        running = [self.runs[self.current]] if self.current in self.runs else []
        return RunQueueView(running=[self.summary(r) for r in running],
                            queued=[self.summary(self.runs[i]) for i in self.queue])

    def summary(self, run: Run) -> RunSummary:
        view = self.view(run)
        return RunSummary(id=run.id, label=run.label, created_at=run.created_at,
                          state=view.state, position=view.position, done=view.done,
                          total=view.total)

    @staticmethod
    def _stages(terminals: dict[str, nodes.Output]):
        """Générations à lancer : les nœuds terminaux, plus chaque passe intermédiaire
        dont l'image sert de référence sans être enregistrée. Une même image n'est
        produite qu'une fois : un « Aperçu de l'image » montre celle d'une autre
        génération quand il y en a une. Renvoie (générations, suivantes, sources de
        chaque passe suivante, aperçus repris d'une autre génération)."""
        outputs = {k: out for k, out in terminals.items() if not out.preview}
        previews = {k: out for k, out in terminals.items() if out.preview}

        def same(image):  # l'analyse des visages ne change pas l'image produite
            return replace(image, faces=None)

        by_image = {same(out.image): key for key, out in outputs.items() if out.image}
        followers: dict[str, list[str]] = {}
        upstream: dict[str, list[str]] = {}
        mirrors: dict[str, tuple[str, StepKind | None]] = {}

        def stage_of(image, prefix: str) -> str:
            if same(image) in by_image:
                return by_image[same(image)]
            key = f"passe:{image.node_id}:{len(outputs)}"
            try:
                out = nodes.image_output(image, prefix)
            except ValueError as exc:
                raise CompileError(str(exc), image.node_id) from exc
            out.intermediate = True  # pas d'« Enregistrer l'image » : non enregistrée
            out.requests = [r.model_copy(update={"save": False}) for r in out.requests]
            outputs[key] = out
            by_image[same(image)] = key
            link(key, out)
            return key

        def link(key: str, out: nodes.Output) -> None:
            ups = []
            for source in out.sources:
                up = stage_of(source, f"{out.prefix.strip() or 'fresque'}-passe")
                ups.append(up)
                if key not in followers.setdefault(up, []):
                    followers[up].append(key)
            if ups:
                upstream[key] = ups

        for key, out in list(outputs.items()):
            link(key, out)
        for key, out in previews.items():
            found = Runs._mirror(out.image, outputs)
            if found is not None:
                mirrors[key] = found
                continue
            outputs[key] = out  # rien d'autre ne la produit : l'aperçu la lance
            by_image.setdefault(same(out.image), key)
            link(key, out)
        return outputs, followers, upstream, mirrors

    @staticmethod
    def _mirror(image: nodes.Image, outputs: dict[str, nodes.Output]):
        """Génération qui produit déjà `image`, à la fin ou à une étape intermédiaire
        (avant une retouche) : (génération, étape ; None pour son image finale)."""
        target = replace(image, faces=None, mesh=None)
        for key, out in outputs.items():
            if out.image is None or not out.requests:
                continue
            steps = [k for k in job_steps(out.requests[0]) if k in IMAGE_STEPS]
            for variant, kind in _variants(out.image):
                if variant != target or kind not in steps:
                    continue
                if kind == steps[-1]:
                    return key, None
                _show_step(out, kind)
                return key, kind
        return None

    @staticmethod
    def _unalias(mirrors, aliases, outputs):
        """Aperçu d'une génération qui n'est pas lancée (elle reprend l'étape d'une
        autre) : il montre cette étape de l'autre."""
        result = {}
        for key, (gen, kind) in mirrors.items():
            if gen in aliases:
                other, alias_kind = aliases[gen]
                if kind is None:
                    kind = alias_kind
                else:
                    _show_step(outputs[other], kind)
                gen = other
            result[key] = (gen, kind)
        return result

    @staticmethod
    def _shared(outputs: dict[str, nodes.Output], followers) -> dict[str, tuple]:
        """Nœuds terminaux qui enregistrent une étape intermédiaire d'une autre génération
        (même image, avant retouche) : elle n'est pas refaite, l'autre génération
        enregistre aussi cette étape. Renvoie {nœud : (génération, étape)}."""
        retouch = {"face_detail": None, "remove_background": False, "analyze_faces": False,
                   "face_reference": None, "mesh3d": None, "upscale": None,
                   "prefix": "fresque", "keep": {}, "preview_steps": []}

        def base(req):
            return req.model_copy(update=retouch)

        def image_steps(req):
            return [k for k in job_steps(req) if k in IMAGE_STEPS]

        aliases = {}
        for key, out in outputs.items():
            if (out.sources or out.intermediate or out.preview or key in followers
                    or key in {target for target, _ in aliases.values()}
                    or not out.requests or any(r.analyze_faces for r in out.requests)
                    or out.requests[0].mesh3d):  # le modèle 3D n'est fait qu'une fois
                continue
            mine = image_steps(out.requests[0])
            for other, full in outputs.items():
                if other == key or other in aliases or full.sources:
                    continue
                theirs = image_steps(full.requests[0]) if full.requests else []
                kind = mine[-1]
                # Même image que le modèle 3D d'une autre génération : reprise de celle-ci.
                same_len = (len(theirs) == len(mine) and bool(full.requests)
                            and full.requests[0].mesh3d is not None)
                if (len(full.requests) != len(out.requests)
                        or len(theirs) < len(mine)
                        or (len(theirs) == len(mine) and not same_len)
                        or theirs[:len(mine)] != mine or kind in full.requests[0].keep
                        or any(base(a) != base(b)
                               for a, b in zip(out.requests, full.requests, strict=True))):
                    continue
                prefix = out.prefix.strip() or "fresque"
                full.requests[:] = [r.model_copy(update={"keep": {**r.keep, kind: prefix}})
                                    for r in full.requests]
                aliases[key] = (other, kind)
                break
        return aliases

    @staticmethod
    def _count(key: str, outputs: dict[str, nodes.Output], upstream: dict[str, list[str]],
               depth: int = 0) -> int:
        """Images produites par une génération : ses demandes, fois le nombre de
        combinaisons des images des passes dont elle reprend les images."""
        n = len(outputs[key].requests)
        if depth > 50:
            return n
        for up in upstream.get(key, ()):
            n *= Runs._count(up, outputs, upstream, depth + 1)
        return n

    def _launch(self, run: Run, key: str, req) -> None:
        job = self.coord.submit(req)
        run.jobs[key].append(job.id)
        self._job_stage[job.id] = (run.id, key)

    def _job_done(self, job) -> None:
        """Job fini : passes suivantes avec son image en référence, puis, quand tout ce
        qui en découle est fini, image suivante du lot."""
        run_id, key = self._job_stage.get(job.id, (None, None))
        run = self.runs.get(run_id)
        if run is None:
            return
        if job.state == State.DONE and not run.cancelled and run.followers.get(key):
            self._follow(run, key, job)
        if self._active(run):
            return
        nxt = next((k for k, reqs in run.pending.items() if reqs), None)
        if nxt is not None and not run.cancelled:
            self._launch(run, nxt, run.pending[nxt].pop(0))
            return
        for image_id in run.temporary:  # exécution finie : images intermédiaires
            self.uploads.delete_temporary(image_id)
        run.temporary.clear()
        if self.current == run.id and not self._starting:  # fini : le suivant part
            self.current = None
            self._next()

    def _active(self, run: Run) -> bool:
        return any(self.coord.jobs[j].state in (State.QUEUED, State.RUNNING)
                   for ids in run.jobs.values() for j in ids if j in self.coord.jobs)

    def _follow(self, run: Run, key: str, job) -> None:
        """Image terminée d'une génération : chaque passe suivante est lancée avec elle,
        combinée à chacune des images déjà terminées de ses autres sources (chaque
        combinaison une seule fois)."""
        data = self.coord.image(job.id)
        info = self.uploads.save(data, f"{run.outputs[key].prefix or 'passe'}.png",
                                 temporary=True)
        if info.get("temporary"):
            run.temporary.append(info["id"])
        run.produced.setdefault(key, []).append(info["id"])
        for nxt in run.followers[key]:
            out = run.outputs[nxt]
            pools = [[info["id"]] if up == key else run.produced.get(up, [])
                     for up in run.upstream[nxt]]
            for combo in itertools.product(*pools):
                for template in out.requests:
                    self._launch(run, nxt, self._fill(out, template, combo))

    def _fill(self, out: nodes.Output, template, combo: tuple[str, ...]):
        """Demande d'une passe suivante, avec les images produites `combo` (une par
        source) à leurs places."""
        update = {}
        if out.source_slots:
            images = list(template.images)
            for slot, index in out.source_slots.items():
                images[slot] = combo[index]
            update["images"] = images
        for name, index in out.source_fields.items():
            image_id = combo[index]
            if name == "face_reference":
                update[name] = image_id
            elif name in ("morphology", "morphology_pose"):
                spec = update.get("morphology", template.morphology)
                part = "person" if name == "morphology" else "pose"
                update["morphology"] = spec.model_copy(update={part: image_id})
            else:  # identity, face_detail : la référence de la spécification
                spec = getattr(template, name)
                update[name] = spec.model_copy(update={"reference": image_id})
        if out.fit_source:
            image_id = combo[out.source_slots[0]]
            ref = nodes.Reference(image_id, *self.uploads.size(image_id), "")
            update["width"], update["height"] = nodes.reference_size(ref)
        return template.model_copy(update=update)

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
            # Passe suivante, en attente des précédentes.
            waiting = bool(out.sources) and not jobs and not run.cancelled
            # Images pas encore lancées : lot traité image après image, passe suivante.
            later = 0
            if not run.cancelled and terminal not in run.aliases:
                later = (len(run.pending.get(terminal, ())) if not out.sources
                         else max(0, self._count(terminal, run.outputs, run.upstream)
                                  - len(jobs)))
            if waiting or later:
                for node_id in out.step_nodes.values():
                    st = statuses.setdefault(node_id, NodeStatus())
                    for _ in range(later):
                        _accumulate(st, State.QUEUED, None, None)
                    st.state = st.state or State.QUEUED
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
                    if (kind == StepKind.ENCODE and job.request.enhanced_prompt
                            and job.request.enhanced_prompt not in st.texts):
                        st.texts.append(job.request.enhanced_prompt)
            # Aperçu du débruitage en cours, affiché dans le nœud Débruitage qui le
            # produit (chaque Débruitage d'une chaîne montre le sien).
            denoise_node = out.step_nodes.get(StepKind.DENOISE)
            preview = next((t for job in jobs for t in job.tasks
                            if t.kind == StepKind.DENOISE and t.state == State.RUNNING
                            and t.preview is not None), None)
            if denoise_node is not None and preview is not None:
                statuses.setdefault(denoise_node, NodeStatus()).preview = (
                    f"{API_PREFIX}/tasks/{preview.id}/preview?n={preview.preview_n}")
            if out.batch_node:  # lot d'images : combien sont traitées
                bst = statuses.setdefault(out.batch_node, NodeStatus())
                for job in jobs:
                    _accumulate(bst, job.state, None,
                                1.0 if job.state == State.DONE else None)
                for _ in range(later):
                    _accumulate(bst, State.QUEUED, None, None)
            if out.intermediate:
                # Pas d'enregistrement : les images s'affichent sur le nœud qui les
                # produit (détourage…), en aperçu.
                kinds = [k for k in IMAGE_STEPS if k in out.step_nodes]
                if kinds:
                    st = statuses.setdefault(out.step_nodes[kinds[-1]], NodeStatus())
                    st.images += [f"{API_PREFIX}/jobs/{j.id}/image" for j in jobs
                                  if j.state == State.DONE]
                continue
            # Nœud terminal : les jobs et leurs images.
            st = statuses.setdefault(terminal, NodeStatus())
            if waiting:
                st.state = st.state or State.QUEUED
            for _ in range(later):
                _accumulate(st, State.QUEUED, None, None)
            for job in jobs:
                _accumulate(st, job.state, None, 1.0 if job.state == State.DONE else None)
                if job.state == State.DONE:
                    st.images.append(f"{API_PREFIX}/jobs/{job.id}/image")
                    if job.file:
                        st.files.append(job.file)
                    if job.model_file or job.request.mesh3d:
                        st.models.append(f"{API_PREFIX}/jobs/{job.id}/model")
                        if job.model_file:
                            st.files.append(job.model_file)
                elif job.state == State.FAILED:
                    st.error = job.error
        for terminal, (key, kind) in run.aliases.items():
            # Image intermédiaire d'une autre génération : ses jobs, cette étape.
            st = statuses.setdefault(terminal, NodeStatus())
            for job in (self.coord.jobs[j] for j in run.jobs[key] if j in self.coord.jobs):
                task = next(t for t in job.tasks if t.kind == kind)
                _accumulate(st, task.state, None, 1.0 if task.state == State.DONE else None)
                if job.state == State.DONE:
                    st.images.append(f"{API_PREFIX}/jobs/{job.id}/image?step={kind.value}")
                    if kind in job.files:
                        st.files.append(job.files[kind])
                elif task.state == State.FAILED:
                    st.error = job.error
        for node_id, (key, kind) in run.mirrors.items():
            # « Aperçu de l'image » d'une autre génération : ses jobs, cette étape.
            st = statuses.setdefault(node_id, NodeStatus())
            jobs = [self.coord.jobs[j] for j in run.jobs[key] if j in self.coord.jobs]
            if not jobs and not run.cancelled:
                st.state = State.QUEUED
            for job in jobs:
                tasks = [t for t in job.tasks if t.kind in IMAGE_STEPS]
                task = next((t for t in tasks if t.kind == kind), tasks[-1])
                _accumulate(st, task.state, None, 1.0 if task.state == State.DONE
                            else task.progress)
                if job.state == State.DONE:
                    step = f"?step={kind.value}" if kind else ""
                    st.images.append(f"{API_PREFIX}/jobs/{job.id}/image{step}")
                elif task.state == State.FAILED or job.state == State.FAILED:
                    st.error = job.error
        for st in statuses.values():
            _finish(st)
        states = {j.state for j in all_jobs}
        position = run_state = None
        if run.id in self.queue:
            position, run_state = self.queue.index(run.id), State.QUEUED
        elif not run.started and run.cancelled:
            run_state = State.CANCELLED
        elif run.error is not None:
            run_state = State.FAILED
        terminals = [k for k, out in run.outputs.items() if not out.intermediate]
        if not run.started:  # images prévues
            done, total = 0, sum(self._count(k, run.outputs, run.upstream)
                                 for k in terminals)
        else:
            done = sum(statuses[k].done for k in terminals if k in statuses)
            total = sum(statuses[k].total for k in terminals if k in statuses)
        if run_state is not None:
            return RunView(id=run.id, state=run_state, created_at=run.created_at,
                           jobs=[j.id for j in all_jobs], nodes=statuses, label=run.label,
                           position=position, error=run.error, done=done, total=total)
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
                       jobs=[j.id for j in all_jobs], nodes=statuses, label=run.label,
                       done=done, total=total)


def _variants(image: nodes.Image):
    """L'image et celles des étapes qui la précèdent (avant détourage, avant
    agrandissement, avant retouche du visage), chacune avec l'étape qui la produit."""
    image = replace(image, faces=None, mesh=None)
    result = []
    for attr, kind in (("background", StepKind.MATTE), ("upscale", StepKind.UPSCALE),
                       ("face_detail", StepKind.FACE)):
        if getattr(image, attr) is not None:
            result.append((image, kind))
            image = replace(image, **{attr: None})
    if image.latent is not None:
        result.append((image, StepKind.DECODE))
    return result


def _show_step(out: nodes.Output, kind: StepKind) -> None:
    """Fait garder l'image de l'étape `kind` des jobs de `out`, pour l'afficher."""
    out.requests[:] = [r if kind in r.preview_steps else
                       r.model_copy(update={"preview_steps": [*r.preview_steps, kind]})
                       for r in out.requests]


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

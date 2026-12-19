"""Routes de l'éditeur pour entraîner un LoRA (page « Entraîner un LoRA »).

Le travail lourd (descriptions par le pup, entraînement) tourne dans un processus à
part, `fresque train-lora --nom … --action …`, exactement comme en ligne de commande :
il réserve le GPU auprès de cette application (les workers se mettent en pause et
rendent leur VRAM), écrit son avancement dans `status.json`, et s'arrête proprement
quand le fichier `stop` apparaît. Un seul travail à la fois par machine.

Entraîner sur une autre machine (qui a rejoint l'application, voir `fresque.machines`) :
l'application lui envoie le projet et les images, son agent lance le même
`fresque train-lora` chez elle et renvoie avancement, descriptions, échantillons et
LoRA terminé, écrits ici comme pour un entraînement local. Seuls les workers de la
machine qui entraîne se mettent en pause ; les autres continuent de générer.
"""

# Pas de `from __future__ import annotations` : FastAPI doit résoudre les annotations
# des routes, dont les types sont importés dans `add_training_routes`.

import io
import json
import os
import secrets
import string
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from fresque.training import dataset as ds
from fresque.training import trainer as tr

THUMB_SIZES = (160, 256, 512)


class Jobs:
    """Le processus d'entraînement en cours (au plus un)."""

    def __init__(self, coord, root: Path, config_path=None, transfers=None):
        self.coord, self.root, self.config_path = coord, root, config_path
        self.proc: subprocess.Popen | None = None
        self.project: str | None = None
        self.action: str | None = None
        self.returncode: int | None = None
        self._lock = threading.Lock()
        self.remote = RemoteJobs(Path(root) / REMOTE_FILE, transfers)

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def view(self) -> dict:
        return {"running": self.running(), "project": self.project, "action": self.action,
                "returncode": self.returncode,
                "pid": self.proc.pid if self.proc is not None else None}

    def start(self, name: str, action: str, *, only_missing: bool, resume: bool,
              port: int) -> dict:
        with self._lock:
            if self.running():
                raise RuntimeError(f"un travail est déjà en cours ({self.project})")
            directory = ds.project_dir(self.root, name)
            args = [sys.executable, "-c",
                    "import sys; from fresque.cli import main; sys.exit(main())"]
            if self.config_path:
                args += ["--config", str(self.config_path)]
            args += ["train-lora", "--nom", name, "--action", action,
                     "--serveur", f"http://127.0.0.1:{port}"]
            if not only_missing:
                args.append("--redecrire")
            if not resume:
                args.append("--recommencer")
            (directory / tr.STOP_FILE).unlink(missing_ok=True)
            log = open(directory / "train.log", "ab")  # noqa: SIM115 (gardé par le processus)
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            self.proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                                         cwd=os.getcwd(), creationflags=flags, env=env)
            log.close()
            self.project, self.action, self.returncode = name, action, None
            threading.Thread(target=self._watch, args=(self.proc,), daemon=True).start()
            return self.view()

    def _watch(self, proc: subprocess.Popen) -> None:
        self.returncode = proc.wait()
        self.coord.clear_hold(self.coord.host)  # au cas où le processus n'a pas pu la lever
        self.coord.request_rescan()  # nouveau LoRA : listé par le nœud LoRA

    def stop(self, name: str) -> None:
        if self.remote.stop(name):
            self.remote.save()
            return
        (ds.project_dir(self.root, name) / tr.STOP_FILE).touch()

    def current(self) -> dict:
        """Travail en cours, local ou distant (le plus récent)."""
        view = self.view() | {"machine": self.coord.host if self.running() else None}
        if not view["running"]:
            remote = self.remote.latest_active()
            if remote is not None:
                view = {"running": True, "project": remote.project, "action": remote.action,
                        "returncode": None, "pid": None, "machine": remote.host}
        return view


REMOTE_SILENCE_S = 90.0  # entraînement distant sans nouvelles : considéré interrompu


@dataclass
class RemoteJob:
    token: str
    project: str
    host: str
    action: str
    last_seen: float = field(default_factory=time.monotonic)
    stop: bool = False
    finished: bool = False
    returncode: int | None = None
    tokens: list = field(default_factory=list)  # transferts à révoquer à la fin

    def active(self) -> bool:
        return not self.finished and time.monotonic() - self.last_seen < REMOTE_SILENCE_S


REMOTE_FILE = "_distants.json"  # entraînements distants en cours (survit à un redémarrage)
REMOTE_TTL_S = 7 * 24 * 3600  # jetons d'un entraînement distant : machine principale
# éteinte plusieurs jours, le LoRA attend sur l'autre machine et revient ensuite


class RemoteJobs:
    """Entraînements lancés sur d'autres machines (au plus un par machine).

    Gardés dans `<entraînement>/_distants.json` avec leurs jetons de transfert : si
    l'application s'arrête pendant l'entraînement, l'autre machine continue, garde
    l'avancement et le LoRA, et les renvoie quand l'application est relancée."""

    def __init__(self, store: Path | None = None, transfers=None):
        self.jobs: dict[str, RemoteJob] = {}
        self.store, self.transfers = store, transfers
        self._lock = threading.Lock()

    def new(self, project: str, host: str, action: str) -> RemoteJob:
        job = RemoteJob(secrets.token_urlsafe(24), project, host, action)
        self.jobs[job.token] = job
        return job

    def save(self) -> None:
        if self.store is None:
            return
        with self._lock:
            jobs = []
            for j in self.jobs.values():
                if j.finished:
                    continue
                grants = {t: self.transfers.export(t) for t in j.tokens} \
                    if self.transfers is not None else {}
                jobs.append({"token": j.token, "project": j.project, "host": j.host,
                             "action": j.action, "stop": j.stop, "grants": grants})
            try:
                if jobs:
                    self.store.parent.mkdir(parents=True, exist_ok=True)
                    write_json(self.store, {"jobs": jobs})
                else:
                    self.store.unlink(missing_ok=True)
            except OSError:
                pass

    def load(self) -> None:
        """Reprend les entraînements distants d'avant un redémarrage."""
        if self.store is None or not self.store.is_file():
            return
        try:
            raw = json.loads(self.store.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for d in raw.get("jobs", []):
            try:
                job = RemoteJob(d["token"], d["project"], d["host"], d.get("action", "train"),
                                stop=bool(d.get("stop")))
            except KeyError:
                continue
            grants = d.get("grants") or {}
            for t, g in grants.items():
                if g and self.transfers is not None:
                    self.transfers.restore(t, g)
            job.tokens = list(grants)
            self.jobs[job.token] = job

    def active(self) -> list[RemoteJob]:
        return [j for j in self.jobs.values() if j.active()]

    def latest_active(self) -> RemoteJob | None:
        jobs = self.active()
        return jobs[-1] if jobs else None

    def running(self, name: str) -> bool:
        return any(j.project == name for j in self.active())

    def on_host(self, host: str) -> RemoteJob | None:
        return next((j for j in self.active() if j.host == host), None)

    def stop(self, name: str) -> bool:
        found = False
        for j in self.active():
            if j.project == name:
                j.stop = found = True
        return found


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(f".tmp{os.getpid()}{threading.get_ident()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    for _ in range(5):  # Windows : le lecteur peut tenir le fichier un instant
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    tmp.unlink(missing_ok=True)


TERMINAL = ("done", "error", "stopped")


def alive(status: dict | None) -> bool:
    """Travail en cours d'après son statut : processus vivant, statut récent (lancé par
    l'éditeur ou par `fresque train-lora` dans un terminal)."""
    import time

    import psutil

    if not status or status.get("state") in TERMINAL:
        return False
    pid = status.get("pid")
    try:
        running = bool(pid) and psutil.pid_exists(int(pid))
    except (ValueError, OverflowError):
        running = False
    # Chargement du modèle ou échantillons : jusqu'à quelques minutes sans écriture.
    return running and time.time() - float(status.get("updated") or 0) < 600


def is_running(directory: Path, name: str, jobs: Jobs) -> bool:
    return (jobs.running() and jobs.project == name) or jobs.remote.running(name) \
        or alive(tr.read_status(directory))


def _summary(directory: Path, project: ds.Project, jobs: Jobs) -> dict:
    status = tr.read_status(directory)
    selected = project.selected()
    if status and status.get("state") not in TERMINAL \
            and not is_running(directory, project.name, jobs):
        status["state"] = "interrupted"  # processus disparu sans finir
    return {"name": project.name, "folder": project.folder, "images": len(project.images),
            "selected": len(selected),
            "captioned": sum(1 for i in selected if i.caption.strip()),
            "state": status.get("state") if status else None,
            "machine": (status or {}).get("machine") or project.machine or None}


def drives() -> list[str]:
    if os.name != "nt":
        return ["/"]
    return [f"{d}:\\" for d in string.ascii_uppercase if Path(f"{d}:\\").exists()]


def browse(path: str | None) -> dict:
    """Sous-dossiers d'un dossier (et nombre d'images qu'il contient directement)."""
    if not path:
        return {"path": "", "parent": None,
                "dirs": [{"name": d, "path": d} for d in drives()]
                + [{"name": "Images (utilisateur)", "path": str(Path.home() / "Pictures")}],
                "images": 0}
    p = Path(path).expanduser()
    if not p.is_dir():
        raise FileNotFoundError(path)
    dirs, images = [], 0
    try:
        for child in sorted(p.iterdir(), key=lambda c: c.name.lower()):
            try:
                if child.is_dir() and not child.name.startswith(("$", ".")):
                    dirs.append({"name": child.name, "path": str(child)})
                elif child.suffix.lower() in ds.IMAGE_EXTENSIONS:
                    images += 1
            except OSError:
                continue
    except PermissionError as exc:
        raise FileNotFoundError(path) from exc
    parent = str(p.parent) if p.parent != p else ""
    return {"path": str(p), "parent": parent, "dirs": dirs, "images": images}


def thumbnail(directory: Path, project: ds.Project, item: ds.ImageItem, size: int) -> bytes:
    """Vignette JPEG (gardée dans `thumbs/`, refaite si l'image change)."""
    from PIL import Image, ImageOps

    source = project.path_of(item)
    st = source.stat()
    cache = directory / "thumbs" / f"{tr._hash(item.file, st.st_size, st.st_mtime_ns, size)}.jpg"
    if cache.is_file():
        return cache.read_bytes()
    with Image.open(source) as im:
        im = ImageOps.exif_transpose(im)
        im.draft("RGB", (size * 2, size * 2))
        im = im.convert("RGB")
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        im.save(buffer, format="JPEG", quality=85)
    cache.parent.mkdir(exist_ok=True)
    cache.write_bytes(buffer.getvalue())
    return buffer.getvalue()


def add_training_routes(app, coord, root: Path, config_path=None, agents=None,
                        transfers=None) -> None:
    from typing import Annotated

    from fastapi import Body, HTTPException, Query, Request, Response
    from fastapi.responses import FileResponse

    from fresque.machines import Agents, Transfers
    from fresque.machines import local_only as _local_only
    from fresque.protocol import API_PREFIX

    prefix = f"{API_PREFIX}/training"
    agents = agents if agents is not None else Agents()
    transfers = transfers if transfers is not None else Transfers()
    jobs = Jobs(coord, root, config_path, transfers)
    jobs.remote.load()
    app.state.training = jobs

    def remote(machine: str | None) -> bool:
        return bool(machine) and machine != coord.host

    def load(name: str) -> tuple[Path, ds.Project]:
        try:
            directory = ds.project_dir(root, name)
        except ValueError:
            raise HTTPException(400, "nom de projet vide") from None
        if not (directory / ds.PROJECT_FILE).is_file():
            raise HTTPException(404, f"projet inconnu : {name}")
        return directory, ds.Project.load(directory)

    def local_only(request: Request) -> None:
        """Choisir un dossier d'une machine : seulement depuis la machine où tourne
        l'application (elle écoute aussi sur le réseau local)."""
        _local_only(request)

    async def fetch_remote_folder(directory: Path, machine: str, folder: str) -> Path:
        """Images d'un dossier d'une autre machine, copiées dans le projet (vignettes,
        descriptions) ; l'entraînement sur cette machine reprend les originaux."""
        images = directory / "images"
        images.mkdir(parents=True, exist_ok=True)
        token = transfers.grant(directory=images, write=True, ttl_s=3600)
        try:
            await agents.call(machine, "upload_folder", {"path": folder, "token": token},
                              timeout_s=900)
        finally:
            transfers.revoke(token)
        return images

    def busy(name: str) -> bool:
        return is_running(ds.project_dir(root, name), name, jobs)

    def full(directory: Path, project: ds.Project) -> dict:
        lora = Path(coord_models_dir()) / "loras" / f"{ds.slug(project.name)}.safetensors"
        return project.to_dict() | {
            "status": tr.read_status(directory), "job": jobs.current(),
            "running": busy(project.name), "presets": ds.PRESETS,
            "lora": lora.name if lora.is_file() else None,
            "summary": _summary(directory, project, jobs)}

    def coord_models_dir() -> Path:
        from fresque.config import load_config

        return load_config(config_path).models_path

    @app.get(f"{prefix}/projects", tags=["entraînement"], summary="Projets d'entraînement")
    def list_projects():
        out = []
        if root.is_dir():
            for directory in sorted(root.iterdir()):
                if (directory / ds.PROJECT_FILE).is_file():
                    try:
                        out.append(_summary(directory, ds.Project.load(directory), jobs))
                    except (ValueError, KeyError, OSError):
                        continue
        return out

    @app.post(f"{prefix}/projects", status_code=201, tags=["entraînement"],
              summary="Créer un projet (ou changer le dossier d'un projet existant)")
    async def create_project(request: Request,
                             name: Annotated[str, Body(embed=True, max_length=64)],
                             folder: Annotated[str, Body(embed=True, max_length=500)],
                             machine: Annotated[str | None,
                                                Body(embed=True, max_length=200)] = None):
        """`machine` : machine où se trouve le dossier (absente : celle-ci). Les images
        d'un dossier d'une autre machine sont copiées dans le projet."""
        local_only(request)
        try:
            directory = ds.project_dir(root, name)
            source, folder_arg = None, folder.strip()
            if remote(machine):
                folder = str(await fetch_remote_folder(directory, machine, folder.strip()))
                source = {"host": machine, "path": folder_arg}
            directory, project = ds.open_project(root, name, folder)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        if remote(machine):
            project.source, project.machine = source, machine
            project.save(directory)
        return full(directory, project)

    @app.get(f"{prefix}/projects/{{name}}", tags=["entraînement"])
    def get_project(name: str):
        return full(*load(name))

    @app.get(f"{prefix}/projects/{{name}}/status", tags=["entraînement"],
             summary="Avancement (léger : sans la liste des images)")
    def get_status(name: str):
        directory, project = load(name)
        return {"status": tr.read_status(directory), "job": jobs.current(),
                "running": busy(name), "summary": _summary(directory, project, jobs),
                "captions": {i.file: i.caption for i in project.images}}

    @app.put(f"{prefix}/projects/{{name}}", tags=["entraînement"],
             summary="Modifier le déclencheur, les réglages, la sélection, les descriptions")
    def update_project(name: str, changes: Annotated[dict, Body()]):
        directory, project = load(name)
        if "trigger" in changes:
            project.trigger = str(changes["trigger"]).strip()[:100]
        if "machine" in changes:
            project.machine = str(changes["machine"] or "")[:200]
        if changes.get("caption_mode") in ds.CAPTION_MODES:
            project.caption_mode = changes["caption_mode"]
        if "settings" in changes:
            status = tr.read_status(directory) or {}
            if busy(name) and status.get("action") != "caption":
                raise HTTPException(409, "entraînement en cours : réglages verrouillés")
            settings = asdict(project.settings) | dict(changes["settings"] or {})
            try:
                project.settings = ds.Settings.from_dict(settings)
            except TypeError as exc:
                raise HTTPException(400, str(exc)) from None
        by_file = {i.file: i for i in project.images}
        for change in changes.get("images") or []:
            item = by_file.get(change.get("file"))
            if item is None:
                continue
            if "include" in change:
                item.include = bool(change["include"])
            if "caption" in change:
                item.caption = str(change["caption"])[:4000]
        project.save(directory)
        return full(directory, project)

    @app.post(f"{prefix}/projects/{{name}}/rescan", tags=["entraînement"],
              summary="Relire le dossier des images")
    async def rescan(name: str):
        directory, project = load(name)
        source = project.source or {}
        if remote(source.get("host")):
            await fetch_remote_folder(directory, source["host"], source["path"])
        try:
            project.rescan()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        project.save(directory)
        return full(directory, project)

    def item_of(project: ds.Project, file: str) -> ds.ImageItem:
        for item in project.images:
            if item.file == file:
                return item
        raise HTTPException(404, f"image inconnue : {file}")

    @app.get(f"{prefix}/projects/{{name}}/thumb", tags=["entraînement"],
             response_class=Response)
    def get_thumb(name: str, file: str = Query(..., max_length=500),
                  size: int = Query(256)):
        directory, project = load(name)
        size = min(THUMB_SIZES, key=lambda s: abs(s - size))
        try:
            data = thumbnail(directory, project, item_of(project, file), size)
        except OSError:
            raise HTTPException(404, f"image illisible : {file}") from None
        return Response(data, media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=3600"})

    @app.get(f"{prefix}/projects/{{name}}/image", tags=["entraînement"],
             response_class=FileResponse)
    def get_image(name: str, file: str = Query(..., max_length=500)):
        _, project = load(name)
        return FileResponse(project.path_of(item_of(project, file)))

    @app.get(f"{prefix}/projects/{{name}}/samples/{{file}}", tags=["entraînement"],
             response_class=FileResponse)
    def get_sample(name: str, file: str):
        directory, _ = load(name)
        path = (directory / "samples" / file).resolve()
        if not path.is_relative_to((directory / "samples").resolve()) or not path.is_file():
            raise HTTPException(404, f"échantillon inconnu : {file}")
        return FileResponse(path)

    @app.get(f"{prefix}/projects/{{name}}/log", tags=["entraînement"],
             response_class=Response, summary="Fin du journal du dernier travail")
    def get_log(name: str, lines: int = Query(60, ge=1, le=1000)):
        directory, _ = load(name)
        path = directory / "train.log"
        text = path.read_bytes()[-200_000:].decode("utf-8", "replace") if path.is_file() else ""
        return Response("\n".join(text.splitlines()[-lines:]), media_type="text/plain")

    @app.post(f"{prefix}/projects/{{name}}/run", tags=["entraînement"],
              summary="Lancer : caption (descriptions), train (entraînement) ou all")
    async def run(name: str, request: Request,
                  action: Annotated[str, Body(embed=True, pattern="^(caption|train|all)$")]
                  = "all",
                  only_missing: Annotated[bool, Body(embed=True)] = True,
                  resume: Annotated[bool, Body(embed=True)] = True,
                  machine: Annotated[str | None, Body(embed=True, max_length=200)] = None):
        """`machine` : où entraîner (absente : la machine choisie dans le projet, sinon
        celle-ci). Seuls les workers de cette machine se mettent en pause."""
        directory, project = load(name)
        if not project.selected():
            raise HTTPException(400, "aucune image cochée")
        machine = machine if machine is not None else project.machine
        if busy(project.name):
            raise HTTPException(409, f"{project.name} : un travail est déjà en cours")
        if remote(machine):
            return await start_remote(directory, project, machine, action,
                                      only_missing, resume)
        if any(alive(tr.read_status(d)) for d in root.iterdir() if d.is_dir()):
            raise HTTPException(409, "un entraînement tourne déjà (lancé depuis un terminal ?)")
        try:
            jobs.start(project.name, action, only_missing=only_missing, resume=resume,
                       port=request.url.port or 8420)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None
        return jobs.current()

    async def start_remote(directory: Path, project: ds.Project, machine: str, action: str,
                           only_missing: bool, resume: bool) -> dict:
        other = jobs.remote.on_host(machine)
        if other is not None:
            raise HTTPException(409, f"un entraînement tourne déjà sur {machine} "
                                     f"({other.project})")
        if not agents.connected(machine):
            raise HTTPException(503, f"{machine} : machine injoignable (Fresque doit y "
                                     "tourner et avoir rejoint cette application)")
        selected = project.selected()
        files = {i.file: project.path_of(i) for i in selected}
        missing = [f for f, p in files.items() if not p.is_file()]
        if missing:
            raise HTTPException(400, f"image introuvable : {missing[0]}")
        lora = f"{ds.slug(project.name)}.safetensors"
        (directory / "samples").mkdir(parents=True, exist_ok=True)
        job = jobs.remote.new(project.name, machine, action)
        images_token = transfers.grant(files=files, ttl_s=REMOTE_TTL_S)
        samples_token = transfers.grant(directory=directory / "samples", write=True,
                                        ttl_s=REMOTE_TTL_S)
        lora_token = transfers.grant(directory=coord_models_dir() / "loras", write=True,
                                     names={lora}, ttl_s=REMOTE_TTL_S)
        job.tokens = [images_token, samples_token, lora_token]
        jobs.remote.save()
        write_json(directory / tr.STATUS_FILE, {
            "action": action, "state": "starting", "machine": machine, "pid": None,
            "message": f"envoi du projet à {machine}…", "started": time.time(),
            "updated": time.time(), "step": 0, "steps": 0, "done": 0, "total": 0,
            "losses": [], "samples": [], "lora": None, "error": None})
        with open(directory / "train.log", "a", encoding="utf-8") as f:
            f.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} : {action} sur {machine} ---\n")
        try:
            await agents.call(machine, "train", {
                "name": project.name, "token": job.token, "project": project.to_dict(),
                "action": action, "only_missing": only_missing, "resume": resume,
                "images_token": images_token, "samples_token": samples_token,
                "lora_token": lora_token, "source": project.source,
                "sizes": {f: p.stat().st_size for f, p in files.items()}}, timeout_s=600)
        except Exception as exc:
            job.finished = True
            transfers.revoke(*job.tokens)
            jobs.remote.save()
            write_json(directory / tr.STATUS_FILE, tr.read_status(directory) | {
                "state": "error", "message": f"lancement sur {machine} impossible",
                "error": str(exc), "updated": time.time()})
            raise HTTPException(getattr(exc, "status", 502), str(exc)) from None
        job.last_seen = time.monotonic()
        return jobs.current()

    @app.post(f"{prefix}/remote/{{token}}", tags=["entraînement"],
              summary="Agent d'une autre machine : avancement d'un entraînement distant")
    def remote_progress(token: str, report: Annotated[dict, Body()]):
        job = jobs.remote.jobs.get(token)
        if job is None:
            raise HTTPException(404, "entraînement distant inconnu")
        job.last_seen = time.monotonic()
        directory = ds.project_dir(root, job.project)
        status = report.get("status") or {}
        finished = bool(report.get("finished"))
        if status:
            status |= {"pid": None, "machine": job.host}
            if finished and status.get("state") not in TERMINAL:
                status |= {"state": "error", "message": f"arrêt inattendu sur {job.host}"}
            elif not finished and status.get("state") in TERMINAL:
                # Terminé là-bas, mais le LoRA n'est pas encore arrivé ici.
                status |= {"state": "finishing", "message": f"retour du LoRA depuis {job.host}…"}
            write_json(directory / tr.STATUS_FILE, status)
        elif finished:
            old = tr.read_status(directory) or {}
            write_json(directory / tr.STATUS_FILE, old | {
                "state": "error", "machine": job.host, "updated": time.time(),
                "message": f"échec sur {job.host} (voir le journal)"})
        captions = report.get("captions") or {}
        if captions:
            project = ds.Project.load(directory)
            changed = False
            for item in project.images:
                text = captions.get(item.file)
                if text and text != item.caption:
                    item.caption, changed = str(text)[:4000], True
            if changed:
                project.save(directory)
        if report.get("log"):
            with open(directory / "train.log", "a", encoding="utf-8") as f:
                f.write(str(report["log"])[-200_000:])
        if finished:
            job.finished, job.returncode = True, report.get("returncode")
            transfers.revoke(*job.tokens)
            jobs.remote.save()
            coord.request_rescan()  # nouveau LoRA : listé par le nœud LoRA
        return {"stop": job.stop}

    @app.post(f"{prefix}/projects/{{name}}/stop", status_code=204, tags=["entraînement"],
              summary="Arrêt propre (sauvegarde de reprise et LoRA du moment)")
    def stop(name: str):
        load(name)
        jobs.stop(name)

    @app.get(f"{prefix}/job", tags=["entraînement"], summary="Travail en cours")
    def job():
        return jobs.current()

    @app.get(f"{prefix}/browse", tags=["entraînement"],
             summary="Parcourir les dossiers de cette machine (choix du dossier d'images)")
    def get_browse(request: Request, path: str = Query("", max_length=500)):
        local_only(request)
        try:
            return browse(path)
        except FileNotFoundError:
            raise HTTPException(404, f"dossier introuvable : {path}") from None

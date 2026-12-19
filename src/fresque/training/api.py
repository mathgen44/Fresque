"""Routes de l'éditeur pour entraîner un LoRA (page « Entraîner un LoRA »).

Le travail lourd (descriptions par le pup, entraînement) tourne dans un processus à
part, `fresque train-lora --nom … --action …`, exactement comme en ligne de commande :
il réserve le GPU auprès de cette application (les workers se mettent en pause et
rendent leur VRAM), écrit son avancement dans `status.json`, et s'arrête proprement
quand le fichier `stop` apparaît. Un seul travail à la fois.
"""

# Pas de `from __future__ import annotations` : FastAPI doit résoudre les annotations
# des routes, dont les types sont importés dans `add_training_routes`.

import io
import os
import string
import subprocess
import sys
import threading
from dataclasses import asdict
from pathlib import Path

from fresque.training import dataset as ds
from fresque.training import trainer as tr

THUMB_SIZES = (160, 256, 512)


class Jobs:
    """Le processus d'entraînement en cours (au plus un)."""

    def __init__(self, coord, root: Path, config_path=None):
        self.coord, self.root, self.config_path = coord, root, config_path
        self.proc: subprocess.Popen | None = None
        self.project: str | None = None
        self.action: str | None = None
        self.returncode: int | None = None
        self._lock = threading.Lock()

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
        self.coord.clear_hold()  # au cas où le processus n'a pas pu la lever
        self.coord.request_rescan()  # nouveau LoRA : listé par le nœud LoRA

    def stop(self, name: str) -> None:
        (ds.project_dir(self.root, name) / tr.STOP_FILE).touch()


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
    return (jobs.running() and jobs.project == name) or alive(tr.read_status(directory))


def _summary(directory: Path, project: ds.Project, jobs: Jobs) -> dict:
    status = tr.read_status(directory)
    selected = project.selected()
    if status and status.get("state") not in TERMINAL \
            and not is_running(directory, project.name, jobs):
        status["state"] = "interrupted"  # processus disparu sans finir
    return {"name": project.name, "folder": project.folder, "images": len(project.images),
            "selected": len(selected),
            "captioned": sum(1 for i in selected if i.caption.strip()),
            "state": status.get("state") if status else None}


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


def add_training_routes(app, coord, root: Path, config_path=None) -> None:
    from typing import Annotated

    from fastapi import Body, HTTPException, Query, Request, Response
    from fastapi.responses import FileResponse

    from fresque.protocol import API_PREFIX

    prefix = f"{API_PREFIX}/training"
    jobs = Jobs(coord, root, config_path)
    app.state.training = jobs

    def load(name: str) -> tuple[Path, ds.Project]:
        try:
            directory = ds.project_dir(root, name)
        except ValueError:
            raise HTTPException(400, "nom de projet vide") from None
        if not (directory / ds.PROJECT_FILE).is_file():
            raise HTTPException(404, f"projet inconnu : {name}")
        return directory, ds.Project.load(directory)

    def local_only(request: Request) -> None:
        """Parcourir les dossiers de la machine : seulement depuis la machine elle-même
        (l'application écoute aussi sur le réseau local)."""
        host = request.client.host if request.client else ""
        if host not in ("127.0.0.1", "::1", "localhost", "testclient"):
            raise HTTPException(403, "choix d'un dossier : seulement depuis la machine où "
                                     "tourne Fresque")

    def busy(name: str) -> bool:
        return is_running(ds.project_dir(root, name), name, jobs)

    def full(directory: Path, project: ds.Project) -> dict:
        lora = Path(coord_models_dir()) / "loras" / f"{ds.slug(project.name)}.safetensors"
        return project.to_dict() | {
            "status": tr.read_status(directory), "job": jobs.view(),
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
    def create_project(request: Request,
                       name: Annotated[str, Body(embed=True, max_length=64)],
                       folder: Annotated[str, Body(embed=True, max_length=500)]):
        local_only(request)
        try:
            directory, project = ds.open_project(root, name, folder)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return full(directory, project)

    @app.get(f"{prefix}/projects/{{name}}", tags=["entraînement"])
    def get_project(name: str):
        return full(*load(name))

    @app.get(f"{prefix}/projects/{{name}}/status", tags=["entraînement"],
             summary="Avancement (léger : sans la liste des images)")
    def get_status(name: str):
        directory, project = load(name)
        return {"status": tr.read_status(directory), "job": jobs.view(),
                "running": busy(name), "summary": _summary(directory, project, jobs),
                "captions": {i.file: i.caption for i in project.images}}

    @app.put(f"{prefix}/projects/{{name}}", tags=["entraînement"],
             summary="Modifier le déclencheur, les réglages, la sélection, les descriptions")
    def update_project(name: str, changes: Annotated[dict, Body()]):
        directory, project = load(name)
        if "trigger" in changes:
            project.trigger = str(changes["trigger"]).strip()[:100]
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
    def rescan(name: str):
        directory, project = load(name)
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
    def run(name: str, request: Request,
            action: Annotated[str, Body(embed=True, pattern="^(caption|train|all)$")] = "all",
            only_missing: Annotated[bool, Body(embed=True)] = True,
            resume: Annotated[bool, Body(embed=True)] = True):
        directory, project = load(name)
        if not project.selected():
            raise HTTPException(400, "aucune image cochée")
        if any(alive(tr.read_status(d)) for d in root.iterdir() if d.is_dir()):
            raise HTTPException(409, "un entraînement tourne déjà (lancé depuis un terminal ?)")
        try:
            jobs.start(project.name, action, only_missing=only_missing, resume=resume,
                       port=request.url.port or 8420)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None
        return jobs.view()

    @app.post(f"{prefix}/projects/{{name}}/stop", status_code=204, tags=["entraînement"],
              summary="Arrêt propre (sauvegarde de reprise et LoRA du moment)")
    def stop(name: str):
        load(name)
        jobs.stop(name)

    @app.get(f"{prefix}/job", tags=["entraînement"], summary="Travail en cours")
    def job():
        return jobs.view()

    @app.get(f"{prefix}/browse", tags=["entraînement"],
             summary="Parcourir les dossiers de cette machine (choix du dossier d'images)")
    def get_browse(request: Request, path: str = Query("", max_length=500)):
        local_only(request)
        try:
            return browse(path)
        except FileNotFoundError:
            raise HTTPException(404, f"dossier introuvable : {path}") from None

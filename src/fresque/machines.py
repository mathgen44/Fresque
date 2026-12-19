"""Machines : piloter depuis l'application principale le Fresque d'une autre machine.

Une machine qui rejoint l'application (`fresque worker --coordinator http://pc:8420`)
y fait déjà calculer ses workers en mode « pull ». Son processus fait aussi tourner un
**agent**, qui va chercher de la même façon les ordres que l'application lui adresse :
parcourir ses dossiers, envoyer les images d'un de ses dossiers, entraîner un LoRA,
recevoir une copie de modèles. Rien n'écoute sur la machine distante : c'est toujours
elle qui appelle l'application (mêmes ports, même confiance que pour les workers).

Les fichiers passent par des **transferts** : un jeton aléatoire, créé par l'application
pour un travail précis, donne accès en lecture ou en écriture à un dossier (ou à une
liste de fichiers) de la machine principale, le temps de ce travail. Sans jeton valide,
rien n'est lu ni écrit ; les routes qui déclenchent ces travaux (choix d'un dossier,
copie de modèles, création d'un projet) ne répondent qu'à la machine elle-même.
"""

# Pas de `from __future__ import annotations` : FastAPI doit résoudre les annotations.

import asyncio
import logging
import os
import platform
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("fresque.machines")

AGENT_TIMEOUT_S = 45.0  # agent muet depuis plus longtemps : machine injoignable
AGENT_WAIT_S = 25.0  # attente longue d'un ordre (une requête à la fois)
SYNC_EVERY_S = 2.0  # envoi de l'avancement d'un entraînement distant
SYNC_RETRY_MAX_S = 60.0  # application injoignable : nouvel essai, de plus en plus espacé
RUN_FILE = "distant.json"  # entraînement pour une autre machine : de quoi tout renvoyer
REMOTE_DIR = "_distant"  # sous-dossier des projets entraînés pour une autre machine


class AgentError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


# --- Côté application principale : ordres et transferts --------------------------------


class Agents:
    """Ordres adressés aux agents des machines, et leurs réponses."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.queues: dict[str, list[dict]] = {}
        self.waiters: dict[str, asyncio.Future] = {}
        self.pending: dict[str, asyncio.Future] = {}
        self.seen: dict[str, float] = {}
        self.info: dict[str, dict] = {}
        self.loop: asyncio.AbstractEventLoop | None = None

    def connected(self, host: str) -> bool:
        return host in self.seen and self.clock() - self.seen[host] <= AGENT_TIMEOUT_S

    def hosts(self) -> list[str]:
        return [h for h in self.seen if self.connected(h)]

    def send(self, host: str, op: str, args: dict | None = None) -> dict:
        """Ordre sans attente de réponse."""
        if not self.connected(host):
            raise AgentError(503, f"{host} : machine injoignable (Fresque n'y tourne pas, "
                                  "ou en version trop ancienne)")
        cmd = {"id": uuid.uuid4().hex[:12], "op": op, "args": args or {}}
        self.queues.setdefault(host, []).append(cmd)
        waiter = self.waiters.get(host)
        if waiter is not None and self.loop is not None:
            # Appelable depuis une route synchrone (autre thread que la boucle).
            self.loop.call_soon_threadsafe(
                lambda: waiter.done() or waiter.set_result(None))
        return cmd

    async def call(self, host: str, op: str, args: dict | None = None,
                   timeout_s: float = 30.0):
        """Ordre dont on attend la réponse (au plus `timeout_s`)."""
        fut = asyncio.get_running_loop().create_future()
        cmd = self.send(host, op, args)
        self.pending[cmd["id"]] = fut
        try:
            return await asyncio.wait_for(fut, timeout_s)
        except TimeoutError:
            raise AgentError(504, f"{host} : pas de réponse ({op})") from None
        finally:
            self.pending.pop(cmd["id"], None)

    async def wait(self, host: str, info: dict | None, wait_s: float) -> list[dict]:
        """Appelé par l'agent : ses ordres en attente (attend au plus `wait_s`)."""
        self.loop = asyncio.get_running_loop()
        self.seen[host] = self.clock()
        if info is not None:
            self.info[host] = info
        if not self.queues.get(host):
            old = self.waiters.get(host)
            if old is not None and not old.done():
                old.set_result(None)
            fut = asyncio.get_running_loop().create_future()
            self.waiters[host] = fut
            try:
                await asyncio.wait_for(asyncio.shield(fut), wait_s)
            except TimeoutError:
                pass
            finally:
                if self.waiters.get(host) is fut:
                    del self.waiters[host]
        self.seen[host] = self.clock()
        cmds, self.queues[host] = self.queues.get(host, []), []
        return cmds

    def answer(self, cmd_id: str, ok: bool, value=None, error: str | None = None) -> None:
        fut = self.pending.get(cmd_id)
        if fut is None or fut.done():
            return
        if ok:
            fut.set_result(value)
        else:
            fut.set_exception(AgentError(502, error or "échec sur la machine distante"))


@dataclass
class Grant:
    directory: Path | None = None  # dossier ouvert (écriture, ou lecture de tout le dossier)
    files: dict[str, Path] | None = None  # ou fichiers précis, par nom relatif
    write: bool = False
    expires: float = 0.0
    names: set[str] | None = None  # écriture : seulement ces noms (None : tous)


class Transfers:
    """Jetons de transfert de fichiers (voir le docstring du module)."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.grants: dict[str, Grant] = {}

    def grant(self, *, directory: Path | None = None, files: dict[str, Path] | None = None,
              write: bool = False, names: set[str] | None = None,
              ttl_s: float = 24 * 3600) -> str:
        token = secrets.token_urlsafe(24)
        self.grants[token] = Grant(Path(directory) if directory else None, files, write,
                                   self.clock() + ttl_s, names)
        return token

    def revoke(self, *tokens: str | None) -> None:
        for t in tokens:
            if t:
                self.grants.pop(t, None)

    def export(self, token: str) -> dict | None:
        """Jeton en JSON (pour le garder sur disque : il survit à un redémarrage)."""
        g = self.grants.get(token)
        if g is None:
            return None
        return {"directory": str(g.directory) if g.directory else None,
                "files": {k: str(v) for k, v in g.files.items()} if g.files is not None
                else None,
                "write": g.write, "names": sorted(g.names) if g.names is not None else None,
                "expires_at": time.time() + (g.expires - self.clock())}

    def restore(self, token: str, data: dict) -> None:
        remaining = float(data.get("expires_at") or 0) - time.time()
        if remaining <= 0:
            return
        files = data.get("files")
        names = data.get("names")
        self.grants[token] = Grant(
            Path(data["directory"]) if data.get("directory") else None,
            {k: Path(v) for k, v in files.items()} if files is not None else None,
            bool(data.get("write")), self.clock() + remaining,
            set(names) if names is not None else None)

    def path(self, token: str, rel: str, write: bool) -> Path:
        g = self.grants.get(token)
        if g is None or self.clock() > g.expires:
            self.grants.pop(token, None)
            raise AgentError(403, "transfert inconnu ou expiré")
        if write != g.write:
            raise AgentError(403, "transfert en " + ("lecture" if g.write is False else
                                                     "écriture") + " seulement")
        rel = rel.replace("\\", "/").lstrip("/")
        if g.files is not None:
            if rel not in g.files:
                raise AgentError(404, f"fichier hors du transfert : {rel}")
            return g.files[rel]
        if g.names is not None and rel not in g.names:
            raise AgentError(403, f"fichier non attendu : {rel}")
        base = g.directory.resolve()
        path = (base / rel).resolve()
        if not path.is_relative_to(base) or path == base:
            raise AgentError(403, f"chemin refusé : {rel}")
        return path


def local_only(request) -> None:
    """Routes qui agissent sur les dossiers des machines : seulement depuis la machine
    où tourne l'application (elle écoute aussi sur le réseau local)."""
    from fastapi import HTTPException

    host = request.client.host if request.client else ""
    if host not in ("127.0.0.1", "::1", "localhost", "testclient"):
        raise HTTPException(403, "seulement depuis la machine où tourne Fresque")


def machine_views(coord, agents: Agents, trainings: dict[str, dict],
                  local_requirements: dict | None) -> list[dict]:
    """Les machines connues : workers regroupés par machine, état, entraînement,
    modèles d'entraînement présents. `trainings` : {machine: {project, state…}}."""
    views: dict[str, dict] = {}
    held = coord.held_hosts()
    for w in coord.worker_views():
        host = w.host or w.name.split(".")[0]
        v = views.setdefault(host, {
            "host": host, "name": w.name, "local": host == coord.host, "gpu": None,
            "vram_total_mib": None, "alive": False, "busy": False, "workers": []})
        v["workers"].append(w.name)
        v["name"] = min(v["workers"], key=len)  # le worker principal, pas une voie
        v["gpu"] = v["gpu"] or (w.hardware or {}).get("gpu")
        if w.metrics and w.metrics.vram_total_mib:
            v["vram_total_mib"] = w.metrics.vram_total_mib
        v["alive"] = v["alive"] or w.alive
        v["busy"] = v["busy"] or (w.alive and w.busy_with is not None)
    for host in agents.hosts():
        views.setdefault(host, {"host": host, "name": host, "local": host == coord.host,
                                "gpu": None, "vram_total_mib": None, "alive": True,
                                "busy": False, "workers": []})
    out = []
    for host, v in views.items():
        info = agents.info.get(host, {}) if agents.connected(host) else {}
        v["agent"] = v["local"] or agents.connected(host)
        v["gpu"] = v["gpu"] or info.get("gpu")
        v["training"] = trainings.get(host)
        v["requirements"] = local_requirements if v["local"] else info.get("requirements")
        v["copy"] = info.get("copy")
        v["home"] = info.get("home")
        if not v["alive"] and not v["agent"]:
            v["state"] = "injoignable"
        elif v["training"] or host in held:
            v["state"] = "entraîne"
        elif v["busy"]:
            v["state"] = "génère"
        else:
            v["state"] = "libre"
        out.append(v)
    out.sort(key=lambda v: (not v["local"], v["name"].lower()))
    return out


def add_machine_routes(app, coord, agents: Agents, transfers: Transfers, *,
                       trainings, local_requirements, copy_sources) -> None:
    """`trainings()` : entraînements en cours par machine ; `local_requirements()` :
    modèles d'entraînement de cette machine ; `copy_sources()` : {clé: (chemin, nom
    relatif)} des modèles d'entraînement de cette machine (pour les copier ailleurs)."""
    from typing import Annotated

    from fastapi import Body, HTTPException, Query, Request
    from fastapi.responses import FileResponse, JSONResponse

    from fresque.protocol import API_PREFIX

    @app.exception_handler(AgentError)
    async def _agent_error(_, exc: AgentError):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    @app.get(f"{API_PREFIX}/machines", tags=["machines"],
             summary="Machines : carte graphique, état, entraînement, modèles présents")
    def list_machines():
        return machine_views(coord, agents, trainings(), local_requirements())

    @app.post(f"{API_PREFIX}/machines/{{host}}/agent/wait", tags=["machines"],
              summary="Agent d'une machine : attendre ses ordres (et donner son état)")
    async def agent_wait(host: str, info: Annotated[dict | None, Body()] = None,
                         wait: float = Query(AGENT_WAIT_S, ge=0, le=60)):
        return await agents.wait(host, info, wait)

    @app.post(f"{API_PREFIX}/machines/{{host}}/agent/{{cmd_id}}", status_code=204,
              tags=["machines"], summary="Agent d'une machine : réponse à un ordre")
    def agent_answer(host: str, cmd_id: str, ok: Annotated[bool, Body(embed=True)],
                     value: Annotated[object, Body(embed=True)] = None,
                     error: Annotated[str | None, Body(embed=True)] = None):
        agents.answer(cmd_id, ok, value, error)

    @app.get(f"{API_PREFIX}/machines/{{host}}/browse", tags=["machines"],
             summary="Parcourir les dossiers d'une machine (choix du dossier d'images)")
    async def browse_machine(host: str, request: Request,
                             path: str = Query("", max_length=500)):
        local_only(request)
        if host == coord.host:
            from fresque.training.api import browse

            try:
                return browse(path)
            except FileNotFoundError:
                raise HTTPException(404, f"dossier introuvable : {path}") from None
        return await agents.call(host, "browse", {"path": path})

    @app.post(f"{API_PREFIX}/machines/{{host}}/copy-models", status_code=202,
              tags=["machines"],
              summary="Copier sur une machine les modèles d'entraînement qui lui manquent")
    def copy_models(host: str, request: Request):
        local_only(request)
        if host == coord.host:
            raise HTTPException(400, "c'est cette machine")
        info = agents.info.get(host, {}) if agents.connected(host) else {}
        missing = [r["key"] for r in (info.get("requirements") or {}).get("items", [])
                   if not r["present"]]
        sources = copy_sources()
        files = {rel: path for key, (path, rel) in sources.items() if key in missing}
        absent = [k for k in missing if k not in sources]
        if not files:
            raise HTTPException(409, "rien à copier : " + (
                f"absents ici aussi ({', '.join(absent)})" if absent else "rien ne manque"))
        token = transfers.grant(files=files, ttl_s=12 * 3600)
        agents.send(host, "copy_models", {"token": token, "files": [
            {"rel": rel, "size": path.stat().st_size} for rel, path in files.items()]})
        return {"files": sorted(files), "absent_here": absent}

    @app.get(f"{API_PREFIX}/transfer/{{token}}/{{rel:path}}", tags=["machines"],
             response_class=FileResponse, summary="Transfert : lire un fichier")
    def transfer_get(token: str, rel: str):
        path = transfers.path(token, rel, write=False)
        if not path.is_file():
            raise HTTPException(404, f"fichier introuvable : {rel}")
        return FileResponse(path)

    @app.put(f"{API_PREFIX}/transfer/{{token}}/{{rel:path}}", status_code=204,
             tags=["machines"], summary="Transfert : écrire un fichier")
    async def transfer_put(token: str, rel: str, request: Request):
        path = transfers.path(token, rel, write=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.part{uuid.uuid4().hex[:6]}")
        try:
            with open(tmp, "wb") as f:
                async for chunk in request.stream():
                    f.write(chunk)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


# --- Côté machine distante : l'agent ---------------------------------------------------


@dataclass
class RemoteRun:
    name: str
    token: str
    directory: Path
    proc: subprocess.Popen | None = None
    log_sent: int = 0
    samples_sent: set = field(default_factory=set)
    started: float = field(default_factory=time.time)
    samples_token: str = ""
    lora_token: str = ""
    base: str = ""
    pid: int | None = None  # processus repris après un redémarrage de l'agent

    def poll(self) -> int | None:
        """None tant que l'entraînement tourne (code de retour inconnu : 0 s'il a été
        repris après un redémarrage de l'agent)."""
        if self.proc is not None:
            return self.proc.poll()
        return None if self.pid and _pid_running(self.pid) else 0

    def save(self, delivered: bool = False) -> None:
        import json

        data = {"name": self.name, "token": self.token, "base": self.base,
                "samples_token": self.samples_token, "lora_token": self.lora_token,
                "pid": self.proc.pid if self.proc is not None else self.pid,
                "started": self.started, "log_sent": self.log_sent,
                "samples_sent": sorted(self.samples_sent), "delivered": delivered}
        tmp = self.directory / f".{RUN_FILE}.tmp"
        try:
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.directory / RUN_FILE)
        except OSError as exc:
            log.warning("suivi non enregistré : %s", exc)

    @classmethod
    def load(cls, directory: Path) -> "RemoteRun | None":
        import json

        try:
            d = json.loads((directory / RUN_FILE).read_text(encoding="utf-8"))
            if d.get("delivered"):
                return None
            return cls(d["name"], d["token"], directory, None, int(d.get("log_sent") or 0),
                       set(d.get("samples_sent") or []), float(d.get("started") or 0),
                       d.get("samples_token", ""), d.get("lora_token", ""),
                       d.get("base", ""), d.get("pid"))
        except (OSError, ValueError, KeyError, TypeError):
            return None


def _pid_running(pid: int) -> bool:
    """Le processus `pid` est-il un entraînement encore vivant ?"""
    try:
        import psutil

        p = psutil.Process(int(pid))
        return p.status() != psutil.STATUS_ZOMBIE and "train-lora" in p.cmdline()
    except Exception:
        return False


class MachineAgent:
    """Agent d'une machine qui a rejoint une application Fresque (voir le module)."""

    def __init__(self, base: str, cfg, config_path=None, *, http=None, host=None,
                 wait_s: float = AGENT_WAIT_S):
        import httpx

        self.base = base.rstrip("/")
        self.cfg, self.config_path = cfg, config_path
        self.host = host or platform.node()
        self.wait_s = wait_s
        self.http = http or httpx.Client(timeout=httpx.Timeout(30, read=AGENT_WAIT_S + 15))
        self.root = Path(cfg.training_path) / REMOTE_DIR
        self.run_: RemoteRun | None = None
        self.copy: dict | None = None
        self._requirements: dict | None = None
        self._req_at = 0.0
        self._stop = threading.Event()

    def _url(self, path: str) -> str:
        from fresque.protocol import API_PREFIX

        return f"{self.base}{API_PREFIX}{path}"

    def roots(self) -> list[Path]:
        return [self.cfg.models_path, *self.cfg.models_extra_paths]

    def requirements(self) -> dict:
        if self._requirements is None or time.monotonic() - self._req_at > 30:
            from fresque.training.trainer import requirements

            try:
                self._requirements = requirements(self.roots())
            except Exception as exc:  # dossier illisible : signalé, sans arrêter l'agent
                self._requirements = {"ready": False, "items": [], "error": str(exc)}
            self._req_at = time.monotonic()
        return self._requirements

    def info(self) -> dict:
        gpu = None
        try:
            import torch

            if torch.cuda.is_available():
                gpu = torch.cuda.get_device_name(0)
        except Exception:
            pass
        r = self.run_
        return {"requirements": self.requirements(), "copy": self.copy,
                "home": str(Path.home()), "gpu": gpu,
                "job": r.name if r and r.poll() is None else None}

    # Boucle

    def run(self) -> None:
        self.resume_pending()
        while not self._stop.is_set():
            try:
                r = self.http.post(self._url(f"/machines/{self.host}/agent/wait"),
                                   params={"wait": self.wait_s}, json=self.info())
                if r.status_code == 404:  # application trop ancienne : pas d'agent
                    self._stop.wait(300)
                    continue
                r.raise_for_status()
                for cmd in r.json():
                    threading.Thread(target=self.handle, args=(cmd,), daemon=True,
                                     name=f"agent-{cmd.get('op')}").start()
            except Exception as exc:
                log.debug("agent : %s", exc)
                self._stop.wait(5.0)

    def stop(self) -> None:
        self._stop.set()

    def resume_pending(self) -> None:
        """Après un redémarrage de cette machine ou de Fresque : reprend le suivi des
        entraînements pour cette application dont tout n'a pas été renvoyé (processus
        encore vivant, ou fini avec un LoRA qui attend d'être envoyé)."""
        if not self.root.is_dir():
            return
        for directory in sorted(self.root.iterdir()):
            run = RemoteRun.load(directory) if directory.is_dir() else None
            if run is None or run.base.rstrip("/") != self.base:
                continue
            if run.poll() is None:
                self.run_ = run
            log.info("suivi repris : %s", run.name)
            threading.Thread(target=self._sync, args=(run,), daemon=True,
                             name="agent-sync").start()

    def handle(self, cmd: dict) -> None:
        op, args = cmd.get("op"), cmd.get("args") or {}
        try:
            value = getattr(self, f"op_{op}")(**args)
            ok, error = True, None
        except Exception as exc:
            log.warning("agent : %s a échoué : %s", op, exc)
            value, ok, error = None, False, str(exc)
        try:
            self.http.post(self._url(f"/machines/{self.host}/agent/{cmd['id']}"),
                           json={"ok": ok, "value": value, "error": error})
        except Exception as exc:
            log.warning("agent : réponse non envoyée (%s)", exc)

    def train_command(self, name: str, directory: Path, action: str, only_missing: bool,
                      resume: bool) -> list[str]:
        """`fresque train-lora` comme sur la machine principale ; GPU réservé auprès de
        l'application (seuls les workers de cette machine se mettent en pause)."""
        args = [sys.executable, "-c",
                "import sys; from fresque.cli import main; sys.exit(main())"]
        if self.config_path:
            args += ["--config", str(self.config_path)]
        args += ["train-lora", "--nom", name, "--action", action, "--serveur", self.base,
                 "--racine", str(self.root), "--sortie", str(directory / "lora")]
        if not only_missing:
            args.append("--redecrire")
        if not resume:
            args.append("--recommencer")
        return args

    # Ordres

    def op_browse(self, path: str = "") -> dict:
        from fresque.training.api import browse

        return browse(path)

    def op_upload_folder(self, path: str, token: str) -> dict:
        """Envoie les images d'un dossier de cette machine (sous-dossiers compris)."""
        from fresque.training.dataset import list_images

        folder = Path(path).expanduser()
        if not folder.is_dir():
            raise FileNotFoundError(f"dossier introuvable sur {self.host} : {path}")
        files = list_images(folder)
        for p in files:
            rel = p.relative_to(folder).as_posix()
            with open(p, "rb") as f:
                self.http.put(self._url(f"/transfer/{token}/{rel}"), content=f,
                              timeout=120).raise_for_status()
        return {"folder": str(folder), "images": len(files)}

    def op_copy_models(self, token: str, files: list[dict]) -> None:
        """Télécharge des modèles depuis l'application, dans models/ de cette machine."""
        total = sum(f["size"] for f in files)
        self.copy = {"state": "copie", "done": 0, "total": total, "file": None}
        try:
            done = 0
            for f in files:
                dest = Path(self.cfg.models_path) / f["rel"]
                self.copy["file"] = f["rel"]
                if dest.is_file() and dest.stat().st_size == f["size"]:
                    done += f["size"]
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + ".part")
                with self.http.stream("GET", self._url(f"/transfer/{token}/{f['rel']}"),
                                      timeout=None) as r:
                    r.raise_for_status()
                    with open(tmp, "wb") as out:
                        for chunk in r.iter_bytes(1 << 20):
                            out.write(chunk)
                            done += len(chunk)
                            self.copy["done"] = done
                os.replace(tmp, dest)
            self.copy = {"state": "terminée", "done": total, "total": total, "file": None}
        except Exception as exc:
            self.copy = {"state": "échec", "error": str(exc), "done": 0, "total": total}
            raise
        finally:
            self._requirements = None  # relu au prochain envoi

    def op_train(self, name: str, token: str, project: dict, action: str,
                 only_missing: bool, resume: bool, images_token: str, samples_token: str,
                 lora_token: str, sizes: dict | None = None,
                 source: dict | None = None) -> dict:
        """Entraîne un projet de l'application ici : images reçues (ou reprises d'un
        dossier de cette machine), `fresque train-lora` lancé comme sur la machine
        principale, avancement, échantillons et LoRA renvoyés au fil de l'eau."""
        from fresque.training.dataset import Project, slug

        if self.run_ and self.run_.poll() is None:
            raise RuntimeError(f"un entraînement tourne déjà sur {self.host} "
                               f"({self.run_.name})")
        directory = self.root / slug(name)
        images = directory / "images"
        images.mkdir(parents=True, exist_ok=True)
        local = Path(source["path"]) if source and source.get("host") == self.host else None
        p = Project.from_dict(project)
        for item in p.images:
            if not item.include:
                continue
            dest = images / item.file
            if dest.is_file() and dest.stat().st_size == (sizes or {}).get(item.file):
                continue
            if local is not None and (local / item.file).is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(local / item.file, dest)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            r = self.http.get(self._url(f"/transfer/{images_token}/{item.file}"), timeout=120)
            r.raise_for_status()
            dest.write_bytes(r.content)
        p.folder = str(images.resolve())
        p.save(directory)
        (directory / "stop").unlink(missing_ok=True)
        args = self.train_command(name, directory, action, only_missing, resume)
        log_file = open(directory / "train.log", "ab")  # noqa: SIM115 (gardé par le processus)
        start = log_file.tell()
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        # Groupe à part : l'entraînement survit à un redémarrage de l'agent (mise à jour).
        proc = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT, env=env,
                                cwd=os.getcwd(), start_new_session=os.name != "nt")
        log_file.close()
        run = RemoteRun(name, token, directory, proc, log_sent=start,
                        samples_token=samples_token, lora_token=lora_token, base=self.base)
        run.save()
        self.run_ = run
        threading.Thread(target=self._sync, args=(run,), daemon=True,
                         name="agent-sync").start()
        log.info("entraînement de %s lancé pour %s", name, self.base)
        return {"pid": proc.pid}

    def _sync(self, run: RemoteRun) -> None:
        """Renvoie l'avancement à l'application jusqu'à la fin du processus, puis le
        LoRA. Application injoignable (arrêtée, PC éteint) : l'entraînement continue
        ici, et tout part dès qu'elle répond à nouveau (rien n'est perdu entre-temps)."""
        delay = SYNC_EVERY_S
        while not self._stop.is_set():
            finished = run.poll() is not None
            try:
                self._push(run, finished)
                delay = SYNC_EVERY_S
                if finished:
                    run.save(delivered=True)
                    return
            except Exception as exc:
                code = getattr(getattr(exc, "response", None), "status_code", None)
                if code in (403, 404):
                    # L'application ne connaît plus ce travail : le LoRA reste ici.
                    log.warning("%s : entraînement inconnu de l'application, suivi arrêté "
                                "(résultat gardé dans %s)", run.name, run.directory)
                    run.save(delivered=True)
                    return
                log.warning("avancement non envoyé : %s", exc)
                delay = min(delay * 2, SYNC_RETRY_MAX_S)
            self._stop.wait(delay)

    def _push(self, run: RemoteRun, finished: bool) -> None:
        import json

        from fresque.training.trainer import STOP_FILE, read_status

        status = read_status(run.directory) or {}
        # Statut d'un travail précédent, pas encore réécrit par celui-ci ? (Le pid ne
        # suffit pas : sous Windows, le Python d'un venv relance un second processus.)
        pid = run.proc.pid if run.proc is not None else run.pid
        if status.get("pid") != pid and \
                float(status.get("started") or 0) < run.started - 1:
            status = {}
        samples = run.directory / "samples"
        for entry in status.get("samples", []):
            for f in entry.get("files", []):
                if f not in run.samples_sent and (samples / f).is_file():
                    self.http.put(self._url(f"/transfer/{run.samples_token}/{f}"),
                                  content=(samples / f).read_bytes()).raise_for_status()
                    run.samples_sent.add(f)
        lora = status.get("lora")
        if finished and lora and status.get("state") in ("done", "stopped"):
            path = run.directory / "lora" / lora
            if path.is_file():
                with open(path, "rb") as f:
                    self.http.put(self._url(f"/transfer/{run.lora_token}/{lora}"), content=f,
                                  timeout=600).raise_for_status()
        log_path = run.directory / "train.log"
        text = ""
        if log_path.is_file():
            with open(log_path, "rb") as f:
                f.seek(run.log_sent)
                # À la fin, tout ce qui reste (l'application en garde la fin).
                data = f.read(5_000_000 if finished else 200_000)
            text = data.decode("utf-8", "replace")
        else:
            data = b""
        captions = {}
        try:
            raw = json.loads((run.directory / "project.json").read_text(encoding="utf-8"))
            captions = {i["file"]: i.get("caption", "") for i in raw.get("images", [])}
        except (OSError, ValueError):
            pass
        r = self.http.post(self._url(f"/training/remote/{run.token}"), json={
            "status": status, "captions": captions, "log": text, "finished": finished,
            "returncode": run.poll()})
        r.raise_for_status()
        run.log_sent += len(data)  # seulement une fois reçu : rien ne se perd
        run.save()
        if (r.json() or {}).get("stop") and not finished:
            (run.directory / STOP_FILE).touch()

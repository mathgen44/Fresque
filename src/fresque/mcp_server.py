"""Serveur MCP de Fresque : les outils de génération offerts à un agent (Claude Code,
Claude Desktop, un éditeur…), par exemple pour créer les assets d'un jeu vidéo.

Lancé par le client MCP avec `fresque mcp` (transport stdio : JSON-RPC 2.0, un message
par ligne sur l'entrée et la sortie standard). Il ne calcule rien lui-même : il relaie
l'API HTTP d'une application Fresque déjà lancée (`fresque serve` ou fresque.bat),
envoie les images de référence, attend la fin des demandes et copie les fichiers
produits (PNG, GLB) là où l'agent les veut, dans le projet du jeu par exemple.

Aucune dépendance en plus : httpx (déjà utilisé par les workers) et Pillow pour les
aperçus. Rien ne doit être écrit sur la sortie standard en dehors des messages : les
journaux vont sur la sortie d'erreur.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import random
import re
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from fresque import __version__ as _version
from fresque.protocol import API_PREFIX

log = logging.getLogger("fresque.mcp")

# Versions du protocole MCP comprises (la plus récente d'abord).
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
FINISHED = ("done", "failed", "cancelled")
SEED_MAX = 2**31 - 1
PREVIEW_SIDE = 512  # côté maximal des aperçus renvoyés à l'agent

INSTRUCTIONS = """\
Fresque generates images and textured 3D models (GLB) locally, on the user's GPU, \
with FLUX.2 Klein, FLUX 3 Image Klein and TRELLIS.2. Use it to create game assets: \
sprites and icons \
(transparent=true gives a PNG with an alpha channel), textures and backgrounds, \
concept art, and 3D props (text_to_3d, or image_to_3d from an existing picture).
Tips: for a sprite or a 3D prop, describe a single whole object, centered, on a plain \
white background, with soft lighting. Keep the same seed, LoRA and reference images \
across assets for a consistent style. Generation takes seconds for an image and one \
to a few minutes for a 3D model. Give `destination` as an absolute path inside the \
game project so the files land where the game expects them.\
"""


class ToolError(Exception):
    """Erreur renvoyée à l'agent comme résultat d'outil (isError), pas comme erreur
    du protocole : il peut la lire et corriger sa demande."""


class Cancelled(Exception):
    """L'agent a annulé l'appel (notifications/cancelled)."""


@dataclass
class CallContext:
    """Un appel d'outil en cours : progression à signaler, annulation demandée."""

    notify: Callable[[float, float | None, str], None] = lambda *a: None
    cancelled: threading.Event = field(default_factory=threading.Event)

    def check(self) -> None:
        if self.cancelled.is_set():
            raise Cancelled


# --- Client de l'API Fresque ---------------------------------------------------------


class Fresque:
    def __init__(self, base_url: str, base_dir: Path, outputs_dir: Path | None,
                 transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.base_dir = base_dir  # chemins relatifs de l'agent
        self.outputs_dir = outputs_dir  # dossier des images de Fresque, s'il est local
        self.http = httpx.Client(base_url=self.base_url, transport=transport,
                                 timeout=httpx.Timeout(30, read=150))

    def request(self, method: str, path: str, **kw) -> httpx.Response:
        try:
            r = self.http.request(method, path, **kw)
        except httpx.TransportError as exc:
            raise ToolError(
                f"Fresque does not answer at {self.base_url} ({exc.__class__.__name__}). "
                "Start the application first (fresque.bat, or `fresque serve`).") from None
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            if isinstance(detail, list):  # erreurs de validation de FastAPI
                detail = "; ".join(f"{'.'.join(map(str, d.get('loc', [])[1:]))}: {d.get('msg')}"
                                   for d in detail)
            raise ToolError(f"Fresque refused the request ({r.status_code}): {detail}")
        return r

    def get(self, path: str, **kw) -> Any:
        return self.request("GET", path, **kw).json()

    def post(self, path: str, **kw) -> Any:
        r = self.request("POST", path, **kw)
        return r.json() if r.content else None

    # Fichiers de l'agent

    def local_path(self, value: str) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.base_dir / path

    def upload(self, value: str) -> str:
        """Envoie une image locale ; renvoie son identifiant. Un identifiant d'image
        déjà envoyée (liste des entrées de l'éditeur) est accepté tel quel."""
        path = self.local_path(value)
        if not path.is_file():
            if "/" not in value and "\\" not in value and not Path(value).suffix:
                return value  # identifiant d'une image déjà envoyée
            raise ToolError(f"image not found: {path}")
        info = self.post(f"{API_PREFIX}/uploads", params={"name": path.name},
                         content=path.read_bytes())
        return info["id"]

    def save(self, url: str, dest: Path | None, fresque_file: str | None,
             default_name: str) -> Path:
        """Copie un résultat. Sans destination : le fichier que Fresque a enregistré,
        s'il est sur cette machine, sinon un téléchargement dans outputs/mcp."""
        if dest is None and fresque_file and self.outputs_dir:
            local = (self.outputs_dir / fresque_file).resolve()
            if local.is_file():
                return local
        if dest is None:
            dest = (self.outputs_dir or self.base_dir / "outputs") / "mcp" / default_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.request("GET", url).content)
        return dest.resolve()

    # Attente

    def wait_job(self, job_id: str, ctx: CallContext, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            ctx.check()
            left = deadline - time.monotonic()
            job = self.get(f"{API_PREFIX}/jobs/{job_id}",
                           params={"wait": max(0.0, min(5.0, left))})
            if job["state"] in FINISHED or left <= 0:
                return job
            ctx.notify(*job_progress(job))

    def wait_run(self, run_id: str, ctx: CallContext, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            ctx.check()
            run = self.get(f"{API_PREFIX}/runs/{run_id}")
            if run["state"] in FINISHED or time.monotonic() >= deadline:
                return run
            total = run.get("total") or 0
            where = (f"queued ({run['position']} before)" if run.get("position")
                     else run["state"])
            ctx.notify(run.get("done", 0), total or None, f"workflow {where}")
            ctx.cancelled.wait(1.5)


def job_progress(job: dict) -> tuple[float, float, str]:
    tasks = job.get("tasks") or []
    done = sum(1 for t in tasks if t["state"] == "done")
    running = next((t for t in tasks if t["state"] == "running"), None)
    progress = done + (running.get("progress") or 0 if running else 0)
    if running:
        message = f"{running['kind']} ({int(100 * (running.get('progress') or 0))} %)"
    else:
        message = job["state"]
    return progress, float(len(tasks) or 1), message


# --- Destinations ----------------------------------------------------------------------


def _slug(text: str, default: str = "fresque") -> str:
    slug = re.sub(r"[^\w .\-]+", "", text, flags=re.UNICODE).strip(" .")[:60]
    return slug or default


def destination(fresque: Fresque, dest: str | None, ext: str, default_stem: str,
                index: int = 0, count: int = 1) -> Path | None:
    """`dest` avec une extension : un fichier (l'extension est remplacée par celle du
    résultat, ex. coffre.glb → coffre.png pour l'image du même objet) ; sans extension :
    un dossier, où le fichier prend `default_stem`. Plusieurs résultats : -1, -2… ajoutés
    au nom. None : pas de destination demandée."""
    if not dest:
        return None
    path = fresque.local_path(dest)
    if not path.suffix:
        return path / (default_stem + ext)
    stem = path.stem + (f"-{index + 1}" if count > 1 else "")
    return path.with_name(stem + ext)


# --- Outils ------------------------------------------------------------------------------


def _image_params(required_prompt: bool) -> dict:
    props = {
        "prompt": {"type": "string", "description": "What to draw. English or French."},
        "width": {"type": "integer", "minimum": 256, "maximum": 2048, "default": 1024,
                  "description": "Multiple of 16."},
        "height": {"type": "integer", "minimum": 256, "maximum": 2048, "default": 1024,
                   "description": "Multiple of 16."},
        "seed": {"type": "integer", "minimum": 0,
                 "description": "Fixed seed for reproducible results; random if omitted."},
        "steps": {"type": "integer", "minimum": 1, "maximum": 100, "default": 4},
        "guidance": {"type": "number", "minimum": 0, "maximum": 20, "default": 1.0},
        "model": {"type": "string", "description": "Model name (see fresque_status); "
                  "default FLUX.2 Klein 4B. FLUX 3 Image Klein 'base' models need about "
                  "50 steps and guidance 3.5 (distilled ones: 16 steps, guidance 1). "
                  "A LoRA must match the model family (FLUX.2 or FLUX 3)."},
        "text_encoder": {"type": "string", "description": "Text encoder file to use with "
                         "the model (see text_encoders in fresque_status: only those "
                         "listed for the model fit). Omit for the automatic choice (the "
                         "most faithful compatible one, e.g. BF16 rather than FP8)."},
        "references": {"type": "array", "items": {"type": "string"}, "maxItems": 4,
                       "description": "Up to 4 reference images (local file paths): "
                       "edit an image, keep a character or a style. The prompt then says "
                       "what to change or how to combine them."},
        "enhance_prompt": {"type": "boolean", "default": False,
                           "description": "Rewrite the prompt first with the FLUX 3 prompt "
                           "upsampler (a detailed English caption, the kind FLUX 3 was "
                           "trained on; with references, it looks at them to describe the "
                           "edited image). Best with FLUX 3 models and short requests. "
                           "Adds ~10–20 s (~30 s more the first time). The rewritten "
                           "prompt is returned as enhanced_prompt."},
        "loras": {"type": "array", "maxItems": 8, "description": "LoRA to apply (see "
                  "fresque_status), e.g. a style LoRA for a consistent look.",
                  "items": {"type": "object", "required": ["name"], "properties": {
                      "name": {"type": "string"},
                      "strength": {"type": "number", "default": 1.0}}}},
    }
    return {"properties": props, "required": ["prompt"] if required_prompt else []}


_FINISH = {
    "transparent": {"type": "boolean", "default": False,
                    "description": "Remove the background: PNG with alpha channel "
                    "(sprites, icons, props)."},
    "upscale": {"type": "number", "enum": [1.5, 2, 4],
                "description": "Enlarge the image by this factor (super-resolution)."},
    "upscale_refine": {"type": "number", "minimum": 0, "maximum": 0.6, "default": 0,
                       "description": "With upscale: re-draw the details (0.2–0.35 is a "
                       "good range; 0 keeps the image as is)."},
}

_MESH = {
    "mesh_seed": {"type": "integer", "minimum": 0, "default": 42},
    "resolution": {"type": "integer", "enum": [1024, 1536], "default": 1024,
                   "description": "Shape detail; 1536 is finer and slower."},
    "faces": {"type": "integer", "minimum": 10000, "maximum": 2000000, "default": 200000,
              "description": "Triangle count of the final mesh; 20000–50000 suits a "
              "real-time game prop."},
    "texture": {"type": "integer", "enum": [1024, 2048, 4096], "default": 2048,
                "description": "Texture size in pixels."},
    "relief": {"type": "boolean", "default": True,
               "description": "Bake a normal map and ambient occlusion."},
    "fill_holes": {"type": "boolean", "default": True},
}

_OUT = {
    "destination": {"type": "string", "description": "Where to copy the result: a file "
                    "path (its extension is replaced by .png or .glb) or a folder. "
                    "Absolute path recommended. Omitted: the file Fresque saved in its "
                    "outputs folder."},
    "wait": {"type": "boolean", "default": True,
             "description": "Wait for the result. false: return the id at once and "
                            "fetch it later with get_result."},
    "timeout": {"type": "integer", "minimum": 10, "maximum": 3600, "default": 900,
                "description": "Seconds to wait before returning the id instead of the "
                               "result (it keeps running; use get_result)."},
}


def _schema(*parts: dict, required: list[str] | None = None, **extra: dict) -> dict:
    props: dict = {}
    req: list[str] = list(required or [])
    for part in parts:
        if "properties" in part:
            props.update(part["properties"])
            req += part.get("required", [])
        else:
            props.update(part)
    props.update(extra)
    return {"type": "object", "properties": props, "required": req,
            "additionalProperties": False}


TOOLS: list[dict] = [
    {"name": "generate_image",
     "title": "Generate an image",
     "description": "Generate one or more images from a prompt (FLUX.2 or FLUX 3 Klein), "
     "optionally from reference images (editing, consistent characters), with background removal "
     "for sprites and upscaling. Returns the file paths and a small preview.",
     "inputSchema": _schema(_image_params(True), _FINISH, _OUT, count={
         "type": "integer", "minimum": 1, "maximum": 16, "default": 1,
         "description": "Number of variants (successive seeds); files get -1, -2… "
         "suffixes."},
         preview={"type": "boolean", "default": True,
                  "description": "Return a downscaled preview to look at."})},
    {"name": "process_image",
     "title": "Process an existing image",
     "description": "Remove the background of and/or upscale an existing image file, "
     "without generating a new one.",
     "inputSchema": _schema(_FINISH, _OUT, required=["image"], image={
         "type": "string", "description": "Local path of the image."},
         preview={"type": "boolean", "default": True})},
    {"name": "image_to_3d",
     "title": "Image to 3D model",
     "description": "Build a textured 3D model (GLB) of the object in an image "
     "(TRELLIS.2): the background is removed first. Extra views of the same object "
     "(back, side) improve the hidden faces. Takes one to a few minutes.",
     "inputSchema": _schema(_MESH, _OUT, required=["image"], image={
         "type": "string", "description": "Local path of the image (front view)."},
         views={"type": "array", "items": {"type": "string"}, "maxItems": 3,
                "description": "Other views of the same object (local paths)."})},
    {"name": "text_to_3d",
     "title": "Text to 3D model",
     "description": "Generate an image of an object from a prompt, then its textured 3D "
     "model (GLB). Both files are returned (destination 'props/chest.glb' gives "
     "props/chest.png and props/chest.glb). Describe one whole object, centered, on a "
     "plain white background.",
     "inputSchema": _schema(_image_params(True), _MESH, _OUT,
                            preview={"type": "boolean", "default": True})},
    {"name": "list_workflows",
     "title": "List saved workflows",
     "description": "Workflows saved in the Fresque node editor; run one with "
     "run_workflow (inspect its settings first with describe_workflow).",
     "inputSchema": _schema()},
    {"name": "describe_workflow",
     "title": "Describe a workflow",
     "description": "Nodes of a saved workflow with their settings (widgets), to know "
     "what run_workflow can override.",
     "inputSchema": _schema(required=["name"], name={"type": "string"})},
    {"name": "run_workflow",
     "title": "Run a saved workflow",
     "description": "Run a workflow saved in the editor, with some settings changed, "
     "and copy what its output nodes save (images, GLB) to a folder.",
     "inputSchema": _schema(_OUT, required=["name"], name={"type": "string"},
                            overrides={
         "type": "object", "description": "Settings to change: 'nodeId.widget' (one "
         "node) or 'widget' (every node that has it) → value, e.g. "
         "{\"2.prompt\": \"a red potion\", \"graine\": 7}. For an image setting, give a "
         "local file path: it is uploaded."})},
    {"name": "get_result",
     "title": "Get a result",
     "description": "Wait for and fetch the result of a request started with wait=false "
     "or that timed out (generation job or workflow run id).",
     "inputSchema": _schema({k: v for k, v in _OUT.items() if k != "wait"},
                            required=["id"], id={"type": "string"},
                            preview={"type": "boolean", "default": True})},
    {"name": "cancel",
     "title": "Cancel a request",
     "description": "Stop a generation job or a workflow run.",
     "inputSchema": _schema(required=["id"], id={"type": "string"})},
    {"name": "fresque_status",
     "title": "Fresque status",
     "description": "Machines connected to Fresque, available models (with the text "
     "encoders that fit each one), LoRA and upscalers, and the run queue.",
     "inputSchema": _schema()},
]


class Tools:
    def __init__(self, fresque: Fresque, max_wait: float | None = None):
        self.f = fresque
        # Plafond d'attente d'un appel : certains clients (Claudio : 120 s) coupent
        # les appels longs ; mieux vaut rendre l'identifiant avant.
        self.max_wait = max_wait

    def _timeout(self, a: dict) -> float:
        timeout = a.get("timeout", 900)
        return min(timeout, self.max_wait) if self.max_wait else timeout

    @staticmethod
    def _pending(info: dict) -> None:
        info["hint"] = (f"still running: call get_result with id {info['id']!r} "
                        "to wait for it and fetch the files")

    # Demandes de génération

    def _image_request(self, a: dict, prefix: str) -> dict:
        req: dict[str, Any] = {"prompt": a.get("prompt", ""), "prefix": prefix}
        for key in ("width", "height", "steps", "guidance", "model", "text_encoder"):
            if a.get(key) is not None:
                req[key] = a[key]
        req["seed"] = a["seed"] if a.get("seed") is not None else random.randint(0, SEED_MAX)
        if a.get("references"):
            req["images"] = [self.f.upload(p) for p in a["references"]]
        if a.get("loras"):
            req["loras"] = a["loras"]
        if a.get("enhance_prompt"):
            req["enhance_prompt"] = True
        return req

    @staticmethod
    def _finish(req: dict, a: dict) -> None:
        if a.get("transparent"):
            req["remove_background"] = True
        if a.get("upscale"):
            req["upscale"] = {"factor": a["upscale"], "refine": a.get("upscale_refine", 0)}

    def _mesh(self, a: dict) -> dict:
        spec = {"seed": a.get("mesh_seed", 42)}
        for key in ("resolution", "faces", "texture", "relief", "fill_holes"):
            if a.get(key) is not None:
                spec[key] = a[key]
        if a.get("views"):
            spec["views"] = [self.f.upload(p) for p in a["views"]]
        return spec

    def _prefix(self, a: dict, fallback: str) -> str:
        dest = a.get("destination")
        if dest and Path(dest).suffix:
            return _slug(Path(dest).stem, fallback)
        return _slug(a.get("prompt", "")[:40], fallback) if a.get("prompt") else fallback

    def _submit(self, req: dict) -> str:
        return self.f.post(f"{API_PREFIX}/jobs", json=req)["id"]

    def _jobs(self, a: dict, reqs: list[dict], ctx: CallContext) -> list[Any]:
        ids = [self._submit(r) for r in reqs]
        if not a.get("wait", True):
            return [{"id": i, "state": "queued",
                     "hint": "fetch it with get_result"} for i in ids], []
        deadline = time.monotonic() + self._timeout(a)
        results, contents = [], []
        for n, job_id in enumerate(ids):
            try:
                job = self.f.wait_job(job_id, ctx, max(1.0, deadline - time.monotonic()))
            except Cancelled:
                for j in ids[n:]:
                    self.f.post(f"{API_PREFIX}/jobs/{j}/cancel")
                raise
            info, extra = self._collect_job(job, a, n, len(ids))
            results.append(info)
            contents += extra
        return results, contents

    def _collect_job(self, job: dict, a: dict, index: int = 0, count: int = 1):
        info: dict[str, Any] = {"id": job["id"], "state": job["state"],
                                "seed": job["request"].get("seed")}
        if job["request"].get("enhanced_prompt"):
            info["enhanced_prompt"] = job["request"]["enhanced_prompt"]
        if job["state"] not in FINISHED:
            self._pending(info)
            return info, []
        if job["state"] != "done":
            info["error"] = job.get("error") or job["state"]
            return info, []
        dest = a.get("destination")
        name = f"{job['request'].get('prefix', 'fresque')}_{job['id']}"
        contents = []
        if job.get("model_url"):
            target = destination(self.f, dest, ".glb", name, index, count)
            info["model"] = str(self.f.save(job["model_url"], target, job.get("model_file"),
                                            name + ".glb"))
        # Modèle 3D d'une image envoyée : l'image détourée n'intéresse pas l'agent.
        if job.get("image_url") and not (job.get("model_url")
                                         and job["request"].get("source_image")):
            target = destination(self.f, dest, ".png", name, index, count)
            path = self.f.save(job["image_url"], target, job.get("file"), name + ".png")
            info["image"] = str(path)
            if a.get("preview", True):
                contents += preview(path)
        return info, contents

    # Outils

    def generate_image(self, a: dict, ctx: CallContext):
        count = a.get("count", 1)
        base = self._image_request(a, self._prefix(a, "fresque"))
        self._finish(base, a)
        reqs = [{**base, "seed": (base["seed"] + i) % (SEED_MAX + 1)} for i in range(count)]
        return self._jobs(a, reqs, ctx)

    def process_image(self, a: dict, ctx: CallContext):
        if not a.get("transparent") and not a.get("upscale"):
            raise ToolError("nothing to do: set transparent and/or upscale")
        req = {"source_image": self.f.upload(a["image"]),
               "prefix": self._prefix(a, _slug(Path(a["image"]).stem))}
        self._finish(req, a)
        return self._jobs(a, [req], ctx)

    def image_to_3d(self, a: dict, ctx: CallContext):
        req = {"source_image": self.f.upload(a["image"]),
               "prefix": self._prefix(a, _slug(Path(a["image"]).stem)),
               "mesh3d": self._mesh(a)}
        return self._jobs({**a, "preview": False}, [req], ctx)

    def text_to_3d(self, a: dict, ctx: CallContext):
        req = self._image_request(a, self._prefix(a, "objet3d"))
        req["mesh3d"] = self._mesh(a)
        return self._jobs(a, [req], ctx)

    def list_workflows(self, a: dict, ctx: CallContext):
        return self.f.get(f"{API_PREFIX}/workflows"), []

    def _schema_nodes(self) -> dict[str, dict]:
        return {n["type"]: n for n in self.f.get(f"{API_PREFIX}/nodes")["nodes"]}

    def describe_workflow(self, a: dict, ctx: CallContext):
        specs = self._schema_nodes()
        doc = self.f.get(f"{API_PREFIX}/workflows/{a['name']}")
        wf = graph_to_workflow(doc, specs)
        nodes = []
        for node_id, n in wf["nodes"].items():
            spec = specs[n["type"]]
            widgets = {}
            for w in spec["widgets"]:
                entry: dict[str, Any] = {"value": n["widgets"].get(w["name"]),
                                         "label": w["label"], "kind": w["kind"]}
                if w["kind"] == "combo" and not w.get("upload") and w.get("options"):
                    entry["options"] = w["options"]
                if w.get("upload") or w["kind"] == "images":
                    entry["kind"] = "image path" if w["kind"] == "combo" else "image paths"
                widgets[w["name"]] = entry
            nodes.append({"id": node_id, "type": n["type"], "title": spec["title"],
                          "output": spec.get("terminal", False), "widgets": widgets,
                          "inputs": {k: f"{v['node']}.{v['output']}"
                                     for k, v in n["inputs"].items()}})
        return {"name": a["name"], "nodes": nodes}, []

    def run_workflow(self, a: dict, ctx: CallContext):
        specs = self._schema_nodes()
        doc = self.f.get(f"{API_PREFIX}/workflows/{a['name']}")
        wf = graph_to_workflow(doc, specs, a.get("overrides") or {}, self.f.upload)
        wf["label"] = f"{a['name']} (MCP)"
        run = self.f.post(f"{API_PREFIX}/runs", json=wf)
        if not a.get("wait", True):
            return {"id": run["id"], "state": run["state"],
                    "hint": "fetch it with get_result"}, []
        return self._finish_run(run["id"], a, ctx, specs)

    def _finish_run(self, run_id: str, a: dict, ctx: CallContext,
                    specs: dict | None = None):
        try:
            run = self.f.wait_run(run_id, ctx, self._timeout(a))
        except Cancelled:
            self.f.post(f"{API_PREFIX}/runs/{run_id}/cancel")
            raise
        info: dict[str, Any] = {"id": run_id, "state": run["state"]}
        if run["state"] not in FINISHED:
            self._pending(info)
            return info, []
        if run.get("error"):
            info["error"] = run["error"]
        dest = a.get("destination")
        folder = self.f.local_path(dest) if dest else None
        if folder is not None and folder.suffix:
            folder = folder.parent
        files, contents = [], []
        for node_id, st in run["nodes"].items():
            # Nœud qui enregistre un modèle 3D : ses GLB ; sinon ses images.
            urls, ext = st.get("models") or [], ".glb"
            if not urls:
                urls, ext = st.get("images") or [], ".png"
            for url in urls:
                job_id = url.split("/jobs/")[1].split("/")[0]
                step = re.search(r"step=(\w+)", url)
                name = f"{node_id}_{job_id}{'_' + step[1] if step else ''}{ext}"
                path = self.f.save(url, folder / name if folder else None, None, name)
                files.append(str(path))
                if ext == ".png" and a.get("preview", False):
                    contents += preview(path)
            if st.get("error"):
                info.setdefault("node_errors", {})[node_id] = st["error"]
        info["files"] = files
        return info, contents

    def get_result(self, a: dict, ctx: CallContext):
        try:
            job = self.f.get(f"{API_PREFIX}/jobs/{a['id']}")
        except ToolError:
            return self._finish_run(a["id"], a, ctx)
        job = self.f.wait_job(job["id"], ctx, self._timeout(a))
        info, contents = self._collect_job(job, a)
        return [info], contents

    def cancel(self, a: dict, ctx: CallContext):
        try:
            return self.f.post(f"{API_PREFIX}/jobs/{a['id']}/cancel")["state"], []
        except ToolError:
            return self.f.post(f"{API_PREFIX}/runs/{a['id']}/cancel")["state"], []

    def fresque_status(self, a: dict, ctx: CallContext):
        workers = self.f.get(f"{API_PREFIX}/workers")
        queue = self.f.get(f"{API_PREFIX}/runs")
        models = sorted({m for w in workers for m in w.get("models") or [w["model"]]})
        return {
            "url": self.f.base_url,
            "machines": [{"name": w["name"], "alive": w["alive"], "paused": w["paused"],
                          "busy": bool(w.get("busy_with")), "roles": w["roles"]}
                         for w in workers],
            "models": models,
            # Encodeurs de texte au choix pour chaque modèle (le premier : automatique).
            "text_encoders": _text_encoders(workers),
            "loras": sorted({x for w in workers for x in w.get("loras") or []}),
            "upscalers": sorted({x for w in workers for x in w.get("upscalers") or []}),
            "queue": {"running": len(queue["running"]), "queued": len(queue["queued"])},
        }, []


def _text_encoders(workers: list[dict]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for w in workers:
        for model, names in (w.get("text_encoders") or {}).items():
            known = found.setdefault(model, [])
            known += [n for n in names if n not in known]
    return found


def preview(path: Path) -> list[dict]:
    """Aperçu réduit (PNG) d'une image, pour que l'agent puisse la regarder."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            im.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE))
            buf = io.BytesIO()
            im.save(buf, "PNG", optimize=True)
        data = buf.getvalue()
    except Exception:  # noqa: BLE001 — l'aperçu est facultatif
        log.warning("aperçu impossible : %s", path, exc_info=True)
        return []
    return [{"type": "image", "mimeType": "image/png",
             "data": base64.b64encode(data).decode("ascii")}]


# --- Workflows enregistrés : graphe de l'éditeur → format d'exécution ---------------


def _widget_slots(widget: dict) -> int:
    """Widgets LiteGraph occupés par un paramètre (les boutons ajoutés par l'éditeur
    prennent une place dans widgets_values, voir addWidget dans app.js)."""
    if widget["kind"] == "images":
        return 3  # le lot, « Ajouter des images… », « Vider le lot »
    if widget["kind"] == "combo" and widget.get("upload"):
        return 2  # l'image, « Envoyer une image… »
    return 1


def graph_to_workflow(doc: dict, specs: dict[str, dict],
                      overrides: dict[str, Any] | None = None,
                      upload: Callable[[str], str] | None = None) -> dict:
    """Comme toWorkflow() dans l'éditeur : nœuds, valeurs des widgets, connexions.
    Les graines en mode « aléatoire » sont tirées ici ; `overrides` s'applique après."""
    graph = doc.get("graph", doc)
    links: dict[int, tuple[int, int]] = {}
    for link in graph.get("links") or []:
        if isinstance(link, dict):
            links[link["id"]] = (link["origin_id"], link["origin_slot"])
        else:  # [id, origine, sortie, cible, entrée, type]
            links[link[0]] = (link[1], link[2])
    by_id = {n["id"]: n for n in graph.get("nodes") or []}
    nodes: dict[str, dict] = {}
    for n in graph.get("nodes") or []:
        spec = specs.get(str(n.get("type", "")).rsplit("/", 1)[-1])
        if spec is None:
            continue  # nœud de l'éditeur seul (note…) ou disparu
        values = n.get("widgets_values") or []
        widgets: dict[str, Any] = {}
        pos = 0
        for w in spec["widgets"]:
            widgets[w["name"]] = values[pos] if pos < len(values) else w.get("default")
            pos += _widget_slots(w)
        for w in spec["widgets"]:
            if not w.get("randomizes"):
                continue
            mode = widgets[w["name"]]
            if w["kind"] == "combo" and mode not in (w.get("options") or ()):
                # Ancienne case « graine aléatoire » (oui/non).
                mode = "fixe" if mode in (False, 0) else w["options"][0]
                widgets[w["name"]] = mode
            if mode is True or mode == "aléatoire":
                target = next(t for t in spec["widgets"] if t["name"] == w["randomizes"])
                lo = int(target.get("min") or 0)
                hi = int(target.get("max") if target.get("max") is not None else SEED_MAX)
                widgets[target["name"]] = random.randint(lo, hi)
        inputs = {}
        for slot in n.get("inputs") or []:
            if slot.get("link") is None or slot["link"] not in links:
                continue
            origin_id, origin_slot = links[slot["link"]]
            origin = by_id.get(origin_id)
            if origin is None:
                continue
            inputs[slot["name"]] = {"node": str(origin_id),
                                    "output": origin["outputs"][origin_slot]["name"]}
        nodes[str(n["id"])] = {"type": spec["type"], "widgets": widgets, "inputs": inputs}

    for key, value in (overrides or {}).items():
        node_id, _, name = key.rpartition(".")
        targets = [node_id] if node_id else [i for i, n in nodes.items()
                                             if name in n["widgets"]]
        if not targets or any(t not in nodes or name not in nodes[t]["widgets"]
                              for t in targets):
            raise ToolError(f"unknown setting: {key} (see describe_workflow)")
        for t in targets:
            spec = specs[nodes[t]["type"]]
            w = next(x for x in spec["widgets"] if x["name"] == name)
            if upload and w["kind"] == "images":
                value = [upload(v) for v in (value if isinstance(value, list) else [value])]
            elif upload and w.get("upload") and isinstance(value, str) and value:
                value = upload(value)
            nodes[t]["widgets"][name] = value
    return {"nodes": nodes}


# --- Protocole (JSON-RPC sur stdio) ----------------------------------------------------


class Server:
    def __init__(self, tools: Tools, out=None, workers: int = 4):
        self.tools = tools
        self.instructions = INSTRUCTIONS
        if tools.max_wait:
            self.instructions += (
                f"\nEach call waits at most {tools.max_wait:.0f} s: a longer request (a 3D "
                "model) returns its id before it is done; then call get_result with "
                "that id, again until the files are there.")
        self.out = out or sys.stdout.buffer
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="mcp-tool")
        self.calls: dict[Any, CallContext] = {}

    def send(self, message: dict) -> None:
        data = json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\n"
        with self.lock:
            self.out.write(data)
            self.out.flush()

    def reply(self, msg_id, result=None, error=None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id}
        if error is not None:
            msg["error"] = error
        else:
            msg["result"] = result
        self.send(msg)

    def handle(self, msg: dict) -> None:
        method, msg_id = msg.get("method"), msg.get("id")
        params = msg.get("params") or {}
        if method is None:
            return  # réponse du client à une requête : le serveur n'en envoie pas
        if msg_id is None:  # notification
            if method == "notifications/cancelled":
                ctx = self.calls.get(params.get("requestId"))
                if ctx:
                    ctx.cancelled.set()
            return
        if method == "initialize":
            asked = params.get("protocolVersion")
            version = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
            self.reply(msg_id, {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "fresque", "title": "Fresque", "version": _version},
                "instructions": self.instructions,
            })
        elif method == "ping":
            self.reply(msg_id, {})
        elif method == "tools/list":
            self.reply(msg_id, {"tools": TOOLS})
        elif method == "tools/call":
            ctx = CallContext()
            token = (params.get("_meta") or {}).get("progressToken")
            if token is not None:
                ctx.notify = lambda p, total, message: self.send({
                    "jsonrpc": "2.0", "method": "notifications/progress",
                    "params": {"progressToken": token, "progress": p,
                               **({"total": total} if total else {}),
                               "message": message}})
            self.calls[msg_id] = ctx
            self.pool.submit(self._call, msg_id, params, ctx)
        else:
            self.reply(msg_id, error={"code": -32601, "message": f"unknown method: {method}"})

    def _call(self, msg_id, params: dict, ctx: CallContext) -> None:
        try:
            self.reply(msg_id, self.call_tool(params.get("name"),
                                              params.get("arguments") or {}, ctx))
        except Cancelled:
            log.info("appel %s annulé", msg_id)  # pas de réponse à une requête annulée
        except Exception as exc:  # noqa: BLE001
            log.exception("outil %s", params.get("name"))
            self.reply(msg_id, {"content": [{"type": "text", "text": f"error: {exc}"}],
                                "isError": True})
        finally:
            self.calls.pop(msg_id, None)

    def call_tool(self, name: str, args: dict, ctx: CallContext) -> dict:
        if name not in {t["name"] for t in TOOLS}:
            return {"content": [{"type": "text", "text": f"unknown tool: {name}"}],
                    "isError": True}
        try:
            result, contents = getattr(self.tools, name)(args, ctx)
        except ToolError as exc:
            return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
        text = json.dumps(result, ensure_ascii=False, indent=1)
        out: dict[str, Any] = {"content": [{"type": "text", "text": text}, *contents]}
        if isinstance(result, dict):
            out["structuredContent"] = result
        failed = isinstance(result, list) and result and all(
            r.get("state") in ("failed", "cancelled") for r in result)
        if failed:
            out["isError"] = True
        return out

    def serve(self, stream=None) -> None:
        stream = stream or sys.stdin.buffer
        for raw in stream:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                self.send({"jsonrpc": "2.0", "id": None,
                           "error": {"code": -32700, "message": "parse error"}})
                continue
            for m in msg if isinstance(msg, list) else [msg]:
                try:
                    self.handle(m)
                except Exception:  # noqa: BLE001
                    log.exception("message %s", m.get("method"))
                    if m.get("id") is not None:
                        self.reply(m["id"], error={"code": -32603, "message": "internal error"})
        self.pool.shutdown(wait=False, cancel_futures=True)


def main(base_url: str, base_dir: Path, outputs_dir: Path | None,
         max_wait: float | None = None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="fresque-mcp %(levelname)s %(message)s")
    # Une ligne par requête (une toutes les 5 s pendant une attente) : trop bavard.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    log.info("relaie %s", base_url)
    Server(Tools(Fresque(base_url, base_dir, outputs_dir), max_wait)).serve()
    return 0

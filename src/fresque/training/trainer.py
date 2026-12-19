"""Entraînement d'un LoRA pour FLUX 3 Image Klein, en PyTorch pur.

Trois étapes, chacune reprenable :

  1. **Description** des images cochées sans description, par le pup de FLUX 3 (sa
     vision) : FLUX 3 a été entraîné sur des légendes de ce style.
  2. **Cache** : chaque image est mise à la taille de son seau puis encodée par le VAE ;
     chaque description par l'encodeur de texte (Qwen3-VL). Le tout est enregistré dans
     `cache/` ; l'encodeur et le VAE quittent ensuite la mémoire.
  3. **Entraînement** sur le modèle « base » (recommandé par BFL pour les LoRA ; le LoRA
     sert aussi avec le modèle distillé), transformer gelé en INT8 (poids seuls, le
     gradient le traverse ; le FP8 natif n'a pas de dérivée), points de contrôle du
     gradient, AdamW 8 bits, LoRA en FP32 calculé en BF16.

Objectif : « flow matching » comme à l'inférence de Fresque. x_σ = (1 − σ)·x₀ + σ·ε et
le modèle prédit la vitesse v = ε − x₀ ; σ est tiré uniformément puis décalé comme le
calendrier du modèle (6,93). Une petite part des pas se fait sans description, pour
garder le guidage sans classifieur du modèle « base ».

Suivi : `status.json` (étape, perte, temps restant, VRAM, échantillons) relu par
l'éditeur ; un fichier `stop` dans le dossier du projet arrête proprement (sauvegarde
de reprise et LoRA du moment). Le LoRA terminé va dans `models/loras/`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
import platform
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from fresque.training.dataset import Project, prepare_image, slug

log = logging.getLogger("fresque.training")

STATUS_FILE = "status.json"
STOP_FILE = "stop"
CHECKPOINT = "checkpoints/state.pt"
LOSS_POINTS = 400  # points de la courbe de perte gardés dans status.json
WARMUP_STEPS = 50
MAX_GRAD_NORM = 1.0
SAMPLE_GUIDANCE = 3.5
SAMPLE_SIZE = 768  # côté des échantillons (en surface : 768², au format du 1er seau)
HOLD_REASON = "Entraînement d'un LoRA"


class Stopped(Exception):
    """Arrêt demandé (fichier `stop`)."""


# --- Suivi ------------------------------------------------------------------------------


class Status:
    """État écrit dans `status.json` (atomique, au plus une fois par seconde sauf
    événement)."""

    def __init__(self, directory: Path, action: str):
        self.path = directory / STATUS_FILE
        self.data: dict = {"action": action, "state": "starting", "message": "",
                           "pid": os.getpid(), "started": time.time(), "step": 0,
                           "steps": 0, "done": 0, "total": 0, "losses": [],
                           "samples": [], "lora": None, "error": None}
        old = self._read()
        if old and action == "train":  # reprise : courbe et échantillons gardés
            for key in ("losses", "samples"):
                self.data[key] = old.get(key, [])
        self._written = 0.0
        self.write(force=True)

    def _read(self) -> dict | None:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def update(self, force: bool = False, **values) -> None:
        self.data.update(values)
        self.write(force)

    def write(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._written < 1.0:
            return
        self.data["updated"] = time.time()
        tmp = self.path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        for _ in range(5):  # Windows : le lecteur peut tenir le fichier un instant
            try:
                os.replace(tmp, self.path)
                break
            except PermissionError:
                time.sleep(0.05)
        self._written = now


def read_status(directory: Path) -> dict | None:
    try:
        return json.loads((directory / STATUS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def downsample(points: list, limit: int = LOSS_POINTS) -> list:
    """Garde au plus `limit` points (moyennes par paires des plus anciens)."""
    while len(points) > limit:
        merged = [[(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
                  for a, b in zip(points[0::2], points[1::2], strict=False)]
        if len(points) % 2:
            merged.append(points[-1])
        points = merged
    return points


# --- Réservation du GPU auprès de Fresque ------------------------------------------------


class GpuHold:
    """Demande à l'application Fresque (si elle tourne) de mettre ses workers en pause
    et de rendre leur VRAM, le temps du travail ; la demande est renouvelée toutes les
    20 s et tombe d'elle-même si ce processus disparaît."""

    def __init__(self, server: str | None, status: Status | None = None,
                 reason: str = HOLD_REASON, wait_s: float = 900.0):
        self.server = server.rstrip("/") if server else None
        self.status, self.reason, self.wait_s = status, reason, wait_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.active = False
        # Seuls les workers de cette machine (celle du GPU entraîné) se mettent en pause :
        # les autres machines continuent de générer.
        self.host = platform.node()

    def _post(self):
        import httpx

        r = httpx.post(f"{self.server}/v1/gpu/hold",
                       json={"reason": self.reason, "seconds": 60, "host": self.host},
                       timeout=5)
        r.raise_for_status()
        return r.json()

    def __enter__(self):
        if not self.server:
            return self
        try:
            reply = self._post()
        except Exception as exc:  # application arrêtée : rien à réserver
            log.info("Fresque injoignable (%s) : GPU non réservé", exc)
            return self
        self.active = True
        self._thread = threading.Thread(target=self._renew, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + self.wait_s
        while True:
            workers = [w for w in reply.get("workers", []) if w.get("alive")]
            if all(w.get("paused") and not w.get("busy") for w in workers):
                break
            if time.monotonic() > deadline:
                raise RuntimeError("les workers de Fresque ne rendent pas le GPU")
            if self.status:
                self.status.update(state="waiting",
                                   message="attente de la fin de la génération en cours")
            time.sleep(2.0)
            reply = self._post()
        time.sleep(1.0)  # la VRAM est rendue juste après la mise en pause
        return self

    def _renew(self) -> None:
        while not self._stop.wait(20.0):
            try:
                self._post()
            except Exception as exc:
                log.warning("renouvellement de la réservation du GPU : %s", exc)

    def __exit__(self, *exc):
        self._stop.set()
        if self.active:
            import httpx

            try:
                httpx.delete(f"{self.server}/v1/gpu/hold", params={"host": self.host},
                             timeout=5)
                # Nouveau LoRA : relu par les workers, listé aussitôt par le nœud LoRA.
                httpx.post(f"{self.server}/v1/nodes/rescan", timeout=20)
            except Exception:
                pass
        return False


# --- Modèles ------------------------------------------------------------------------------


def base_model(roots: list[Path]):
    """Entrée du catalogue du modèle FLUX 3 « base » (non distillé)."""
    from fresque import catalog as cat

    entries = [e for e in cat.scan(roots).entries.values()
               if e.family == "flux3" and not e.distilled]
    if not entries:
        raise RuntimeError(
            "modèle FLUX 3 Image Klein « base » introuvable : déposer "
            "flux3-image-klein-base-….safetensors (dépôt Hugging Face "
            "black-forest-labs/flux-3-image-klein-comfy) dans models/diffusion_models")
    entries.sort(key=lambda e: ("base" not in e.name.lower(), e.name))
    return entries[0]


REQUIREMENTS = {  # modèles qu'il faut sur une machine pour y entraîner un LoRA
    "base": "FLUX 3 Image Klein « base »",
    "text_encoder": "encodeur de texte Qwen3-VL",
    "vae": "VAE de FLUX 3",
    "pup": "pup (GGUF)",
    "pup_vision": "vision du pup (mmproj GGUF)",
}


def requirement_files(roots: list[Path]) -> dict[str, tuple[Path, str]]:
    """Modèles d'entraînement présents : {clé: (chemin, chemin relatif à son dossier de
    modèles, ex. diffusion_models/….safetensors)}."""
    from fresque import catalog as cat

    roots = [Path(r) for r in roots]
    c = cat.scan(roots)

    def rel(path: Path) -> str:
        path = Path(path)
        for root in roots:
            try:
                return path.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                continue
        return path.name

    found: dict[str, Path] = {}
    entries = [e for e in c.entries.values() if e.family == "flux3" and not e.distilled]
    entries.sort(key=lambda e: ("base" not in e.name.lower(), e.name))
    if entries:
        e = entries[0]
        if e.transformer is not None:
            found["base"] = e.transformer.path
        if e.text_encoder is not None:
            found["text_encoder"] = e.text_encoder.path
        if e.vae is not None:
            found["vae"] = e.vae.path
    if c.upsampler is not None:
        found["pup"] = c.upsampler.path
        if c.upsampler.vision is not None:
            found["pup_vision"] = c.upsampler.vision
    return {k: (Path(p), rel(p)) for k, p in found.items()}


def requirements(roots: list[Path]) -> dict:
    """Ce qu'il faut pour entraîner ici : {ready, items: [{key, label, present, file}]}.
    Le VAE n'est demandé que si le modèle « base » en désigne un (sinon celui de FLUX.2)."""
    files = requirement_files(roots)
    keys = [k for k in REQUIREMENTS if k != "vae" or "vae" in files]
    items = [{"key": k, "label": REQUIREMENTS[k], "present": k in files,
              "file": files[k][1] if k in files else None} for k in keys]
    return {"ready": all(i["present"] for i in items), "items": items}


def text_encoder_format() -> str:
    """BF16 (le plus fidèle : le cache est calculé une fois) si la carte a 12 Go ou plus."""
    import torch

    total = torch.cuda.mem_get_info()[1] if torch.cuda.is_available() else 0
    return "bf16" if total >= 12 * 2**30 else "int8wo"


def free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _hash(*parts) -> str:
    return hashlib.sha1("\x1f".join(str(p) for p in parts).encode()).hexdigest()[:20]


@dataclass
class Example:
    tokens: object  # (1, n, 128) BF16, sur le CPU
    h: int  # grille de jetons
    w: int
    text: str  # clé de l'embedding de la description


# --- Entraîneur -----------------------------------------------------------------------------


class Trainer:
    def __init__(self, directory: Path, *, models_dir: Path, roots: list[Path],
                 cache_dir: Path, server: str | None = None,
                 lora_dir: Path | str | None = None):
        self.dir = Path(directory)
        self.project = Project.load(self.dir)
        self.models_dir, self.roots = Path(models_dir), list(roots)
        self.quant_cache = Path(cache_dir) / "quantized"
        self.server = server
        self.lora_dir = Path(lora_dir) if lora_dir else self.models_dir / "loras"

    @property
    def lora_path(self) -> Path:
        return self.lora_dir / f"{slug(self.project.name)}.safetensors"

    def stop_requested(self) -> bool:
        return (self.dir / STOP_FILE).exists()

    def _check_stop(self) -> None:
        if self.stop_requested():
            raise Stopped

    def run(self, action: str, *, only_missing: bool = True, resume: bool = True) -> int:
        """`action` : caption (descriptions), train (cache puis entraînement) ou all."""
        (self.dir / STOP_FILE).unlink(missing_ok=True)
        status = Status(self.dir, action)
        try:
            with GpuHold(self.server, status):
                if action in ("caption", "all"):
                    self.caption(status, only_missing=only_missing)
                if action == "caption":
                    status.update(force=True, state="done")
                if action in ("train", "all"):
                    self.train(status, resume=resume)
        except Stopped:
            status.update(force=True, state="stopped", message="arrêté à la demande")
            return 0
        except Exception as exc:
            log.exception("échec de l'entraînement")
            status.update(force=True, state="error", error=f"{type(exc).__name__}: {exc}",
                          message=str(exc))
            return 1
        finally:
            (self.dir / STOP_FILE).unlink(missing_ok=True)
        return 0

    # --- 1. Descriptions -----------------------------------------------------------

    def caption(self, status: Status, *, only_missing: bool = True) -> None:
        from PIL import Image

        from fresque.pipelines.pup import name_subject
        from fresque.worker import default_upsampler

        # Mode sujet sans déclencheur : rien pour porter l'apparence, descriptions
        # complètes.
        subject = self.project.caption_mode == "subject" and bool(self.project.trigger)
        todo = [i for i in self.project.selected() if not (only_missing and i.caption.strip())]
        status.update(force=True, state="captioning", done=0, total=len(todo),
                      message=f"{len(todo)} image(s) à décrire")
        if not todo:
            return
        status.update(force=True, message="chargement du pup (vision)")
        upsampler = default_upsampler(self.roots, self.quant_cache)
        if not upsampler.vision:
            raise RuntimeError("la vision du pup (mmproj-…gguf) manque : description "
                               "impossible")
        t0 = time.perf_counter()
        try:
            for n, item in enumerate(todo):
                self._check_stop()
                with Image.open(self.project.path_of(item)) as im:
                    im.load()
                    # Sans le déclencheur : cité dans la consigne, le pup l'écrit dans
                    # l'image (étiquette inventée). Il est ajouté en tête à l'entraînement.
                    text = upsampler.describe(im, subject=subject)
                if subject:
                    text = name_subject(text, self.project.trigger)
                # Relu juste avant d'écrire : l'éditeur a pu modifier d'autres images.
                fresh = Project.load(self.dir)
                for other in fresh.images:
                    if other.file == item.file:
                        other.caption = text
                fresh.save(self.dir)
                self.project = fresh
                elapsed = time.perf_counter() - t0
                status.update(done=n + 1, message=f"{item.file} décrite",
                              eta_s=elapsed / (n + 1) * (len(todo) - n - 1))
        finally:
            del upsampler
            free_cuda()
        status.update(force=True, message=f"{len(todo)} description(s) en "
                                          f"{time.perf_counter() - t0:.0f} s")

    # --- 2. Cache ------------------------------------------------------------------

    def _sample_prompts(self) -> list[str]:
        s = self.project.settings
        if s.sample_prompts:
            return [p for p in s.sample_prompts if p.strip()][:4]
        # Un prompt court avec le déclencheur (ce que le LoRA apprend vraiment à
        # évoquer), puis une description du jeu d'images.
        captions = [self.project.caption_for_training(i) for i in self.project.selected()]
        short = [f"A picture of {self.project.trigger}."] if self.project.trigger else []
        return (short + captions[len(captions) // 2:len(captions) // 2 + 1]
                + captions[:1])[:2]

    def prepare_cache(self, status: Status, entry) -> tuple[list[Example], dict, list]:
        """Latents et embeddings (calculés une fois, puis relus du disque)."""
        import numpy as np
        import torch
        from safetensors.torch import load_file, save_file

        from fresque.pipelines.flux3_klein import Flux3Klein
        from fresque.pipelines.sources import FilesSource, base_assets

        s = self.project.settings
        items = self.project.selected()
        if not items:
            raise RuntimeError("aucune image cochée")
        missing = [i.file for i in items if not i.caption.strip() and not self.project.trigger]
        if missing:
            raise RuntimeError(f"{len(missing)} image(s) sans description (ex. {missing[0]}) : "
                               "les décrire ou donner un mot déclencheur")
        cache = self.dir / "cache"
        cache.mkdir(exist_ok=True)
        fmt = text_encoder_format()
        te = entry.text_encoder
        te_tag = f"{te.name}-{te.revision}-{fmt}"
        vae_tag = entry.vae.name if entry.vae else "flux2-vae"

        def latent_file(item) -> Path:
            st = self.project.path_of(item).stat()
            key = _hash(item.file, st.st_size, st.st_mtime_ns, s.resolution, vae_tag)
            return cache / f"lat-{key}.safetensors"

        def text_file(caption: str) -> Path:
            return cache / f"txt-{_hash(caption, te_tag)}.safetensors"

        captions = {self.project.caption_for_training(i) for i in items}
        prompts = self._sample_prompts()
        texts = captions | set(prompts) | {""}
        todo_lat = [i for i in items if not latent_file(i).is_file()]
        todo_txt = [t for t in texts if not text_file(t).is_file()]
        status.update(force=True, state="caching", done=0,
                      total=len(todo_lat) + len(todo_txt),
                      message="préparation des images et des descriptions")
        if todo_lat or todo_txt:
            source = FilesSource(entry, base_assets(self.models_dir), self.roots)
            engine = Flux3Klein(source, "gpu", formats={"text_encoder": fmt},
                                components=("text_encoder", "vae"),
                                quant_cache_dir=self.quant_cache)
            done = 0
            try:
                with torch.inference_mode():
                    for text in todo_txt:
                        self._check_stop()
                        emb = engine._embed(text, engine.device).to("cpu").contiguous()
                        save_file({"embeds": emb}, str(text_file(text)))
                        done += 1
                        status.update(done=done)
                    engine.residency.evict("text_encoder")
                    engine._ensure("vae")
                    upscaled = 0
                    for item in todo_lat:
                        self._check_stop()
                        image, up = prepare_image(self.project.path_of(item), s.resolution)
                        upscaled += up
                        pixels = torch.from_numpy(np.asarray(image).copy())
                        pixels = pixels.permute(2, 0, 1)[None].float() / 127.5 - 1.0
                        latents, tokens = engine._vae_tokens(pixels)
                        save_file({"tokens": tokens.to("cpu", torch.bfloat16).contiguous(),
                                   "grid": torch.tensor(latents.shape[-2:])},
                                  str(latent_file(item)))
                        done += 1
                        status.update(done=done, message=f"{item.file} → {image.width}×"
                                                         f"{image.height}")
                    if upscaled:
                        log.warning("%d image(s) plus petites que leur seau : agrandies",
                                    upscaled)
            finally:
                del engine
                free_cuda()
        examples = []
        for item in items:
            data = load_file(str(latent_file(item)))
            h, w = (int(v) for v in data["grid"])
            examples.append(Example(data["tokens"], h, w,
                                    self.project.caption_for_training(item)))
        embeds = {t: load_file(str(text_file(t)))["embeds"] for t in texts}
        return examples, embeds, prompts

    # --- 3. Entraînement -----------------------------------------------------------

    def train(self, status: Status, *, resume: bool = True) -> None:
        import bitsandbytes as bnb
        import torch
        import torch.nn.functional as F

        from fresque import metrics
        from fresque.pipelines.flux3_klein import (
            SHIFT,
            Flux3Klein,
            StageTimings,
            image_ids,
            text_ids,
        )
        from fresque.pipelines.sources import FilesSource, base_assets
        from fresque.training.network import LoraNetwork

        s = self.project.settings
        entry = base_model(self.roots)
        examples, embeds, prompts = self.prepare_cache(status, entry)
        self._check_stop()
        status.update(force=True, state="loading", steps=s.steps,
                      message=f"chargement de {entry.name} (INT8)")
        metrics.reset_vram_peak()
        source = FilesSource(entry, base_assets(self.models_dir), self.roots)
        engine = Flux3Klein(source, "gpu", formats={"transformer": "int8wo"},
                            components=("transformer", "vae"),
                            quant_cache_dir=self.quant_cache)
        transformer = engine.pipe.transformer
        transformer.requires_grad_(False)
        if s.gradient_checkpointing:
            transformer.enable_gradient_checkpointing()
        device = engine.device
        network = LoraNetwork(transformer, s.rank, device=device, seed=s.seed)
        network.attach()
        params = network.parameters()
        optimizer = bnb.optim.AdamW8bit(params, lr=s.learning_rate, betas=(0.9, 0.999),
                                        weight_decay=1e-4)
        warmup = min(WARMUP_STEPS, max(1, s.steps // 20))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda k: min(1.0, (k + 1) / warmup))

        start, losses = 0, list(status.data.get("losses") or [])
        ckpt = self.dir / CHECKPOINT
        rng = random.Random(s.seed)
        if resume and ckpt.is_file():
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            if state.get("rank") == s.rank and state.get("resolution") == s.resolution:
                network.load_raw_state(state["network"])
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                start = int(state["step"])
                rng.setstate(state["rng"])
                torch.set_rng_state(state["torch_rng"])
                log.info("reprise au pas %d", start)
            else:
                log.warning("sauvegarde d'un autre réglage (rang ou résolution) : ignorée")
                losses = []
        elif not resume:
            losses, status.data["samples"] = [], []
        if start >= s.steps:
            log.info("entraînement déjà terminé (%d pas)", start)

        empty = embeds[""].to(device, torch.bfloat16)
        sample_embeds = [torch.cat([embeds[p], embeds[""]], dim=1) for p in prompts]
        id_cache: dict = {}

        def ids_for(h: int, w: int):
            if (h, w) not in id_cache:
                id_cache[(h, w)] = image_ids(h, w).to(device)
            return id_cache[(h, w)]

        sample_size = self._sample_size(examples)

        def make_samples(step: int) -> None:
            if not sample_embeds:
                return
            status.update(force=True, state="sampling", message=f"échantillons du pas {step}")
            out = self.dir / "samples"
            out.mkdir(exist_ok=True)
            names = []
            for k, emb in enumerate(sample_embeds):
                t = StageTimings()
                lat = engine.denoise(emb, width=sample_size[0], height=sample_size[1],
                                     steps=s.sample_steps, guidance=SAMPLE_GUIDANCE,
                                     seed=s.seed + k, timings=t)
                image = engine.decode(lat, t)
                name = f"pas{step:05d}_{k}.jpg"
                image.save(out / name, quality=90)
                names.append(name)
            samples = [x for x in status.data.get("samples", []) if x["step"] != step]
            samples.append({"step": step, "files": names, "size": list(sample_size)})
            status.update(force=True, samples=samples, state="training",
                          message=f"échantillons du pas {step} prêts")

        def save_checkpoint(step: int) -> None:
            ckpt.parent.mkdir(exist_ok=True)
            tmp = ckpt.with_suffix(f".tmp{os.getpid()}")
            torch.save({"network": network.raw_state(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "step": step,
                        "rank": s.rank, "resolution": s.resolution, "rng": rng.getstate(),
                        "torch_rng": torch.get_rng_state()}, tmp)
            os.replace(tmp, ckpt)

        def export(step: int, final: bool) -> Path:
            meta = {"fresque_version": __import__("fresque").__version__,
                    "ss_base_model_version": "flux3_image_klein_base",
                    "ss_network_dim": str(s.rank), "ss_network_alpha": str(network.alpha),
                    "ss_steps": str(step), "ss_resolution": str(s.resolution),
                    "ss_learning_rate": str(s.learning_rate),
                    "ss_num_train_images": str(len(examples)),
                    "fresque_trigger": self.project.trigger,
                    "fresque_complete": "1" if final else "0"}
            network.save(self.lora_path, meta)
            return self.lora_path

        status.update(force=True, state="training", step=start, steps=s.steps,
                      images=len(examples), lora_params=network.numel(),
                      message=f"{len(examples)} images, rang {s.rank}, "
                              f"{s.resolution} px")
        if start == 0 and s.sample_every:
            make_samples(0)  # modèle d'origine : point de comparaison
        order: list[int] = []
        t0, done_here, ema = time.perf_counter(), 0, None
        step = start
        try:
            for step in range(start, s.steps):
                if self.stop_requested():
                    raise Stopped
                if not order:
                    order = list(range(len(examples)))
                    rng.shuffle(order)
                ex = examples[order.pop()]
                x0 = ex.tokens.to(device, torch.float32)
                context = empty if rng.random() < s.caption_dropout \
                    else embeds[ex.text].to(device, torch.bfloat16)
                u = min(max(rng.random(), 1e-4), 1 - 1e-4)
                sigma = SHIFT * u / (1 + (SHIFT - 1) * u)
                noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(
                    rng.getrandbits(62)), dtype=torch.float32).to(device)
                xt = (1 - sigma) * x0 + sigma * noise
                pred = transformer(
                    hidden_states=xt.to(torch.bfloat16), encoder_hidden_states=context,
                    timestep=torch.full((1,), sigma, device=device, dtype=torch.bfloat16),
                    img_ids=ids_for(ex.h, ex.w),
                    txt_ids=text_ids(context.shape[1]).to(device), return_dict=False)[0]
                loss = F.mse_loss(pred.float(), noise - x0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                value = loss.detach().item()
                if not math.isfinite(value):
                    raise RuntimeError(f"perte non finie au pas {step + 1} : baisser le taux "
                                       "d'apprentissage")
                ema = value if ema is None else 0.98 * ema + 0.02 * value
                done_here += 1
                losses.append([step + 1, value])
                losses = downsample(losses)
                elapsed = time.perf_counter() - t0
                per_step = elapsed / done_here
                status.update(step=step + 1, loss=value, loss_avg=ema, s_per_step=per_step,
                              eta_s=per_step * (s.steps - step - 1), losses=losses,
                              vram_peak_mib=metrics.peak_vram_mib(),
                              ram_peak_mib=metrics.peak_ram_mib(),
                              lr=scheduler.get_last_lr()[0])
                n = step + 1
                if s.save_every and n % s.save_every == 0 and n < s.steps:
                    save_checkpoint(n)
                if s.sample_every and n % s.sample_every == 0 and n < s.steps:
                    make_samples(n)
                    t0, done_here = time.perf_counter(), 0  # échantillons hors moyenne
            step = s.steps
            path = export(step, final=True)
            save_checkpoint(step)
            if s.sample_every:
                make_samples(step)
            status.update(force=True, state="done", step=step, lora=path.name,
                          message=f"LoRA enregistré : {path.name}",
                          vram_peak_mib=metrics.peak_vram_mib(),
                          finished=time.time())
        except Stopped:
            n = int(status.data.get("step") or step)
            if n > 0:
                save_checkpoint(n)
                path = export(n, final=False)
                status.update(force=True, lora=path.name)
            raise
        finally:
            network.detach()
            engine = transformer = optimizer = None  # noqa: F841 (mémoire rendue)
            free_cuda()

    @staticmethod
    def _sample_size(examples: list[Example]) -> tuple[int, int]:
        """Format du premier exemple, d'une surface de SAMPLE_SIZE²."""
        from fresque.training.dataset import bucket_for

        ex = examples[0]
        return bucket_for(ex.w, ex.h, SAMPLE_SIZE)

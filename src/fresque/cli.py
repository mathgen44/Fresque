"""Point d'entrée en ligne de commande : `fresque <commande>`.

  hw           profil matériel
  generate     génération locale (une machine)
  serve        lance l'application : coordinateur (API) + worker local
  worker       rejoint une application Fresque comme worker
  coordinator  coordinateur seul, sans calcul local
  submit       envoie des demandes à l'application et récupère les images
  upsample     réécrit un prompt avec le « prompt upsampler » de FLUX 3 (pup)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

from fresque import quiet

quiet.install()  # avant tout import de torch : certains messages sont émis à l'import

from fresque import hardware_profile, scheduler  # noqa: E402
from fresque.config import DEFAULT_PATHS, load_config  # noqa: E402


def _cmd_models(args: argparse.Namespace) -> int:
    from fresque import catalog, lora

    cfg = load_config(args.config)
    roots = model_roots(cfg)
    found = catalog.scan(roots)
    print("Dossiers : " + ", ".join(str(Path(r).resolve()) for r in roots))
    print("  (déposer les fichiers dans diffusion_models/, text_encoders/, vae/, loras/ et "
          "prompt_upsamplers/)\n")
    if found.entries:
        print("Modèles disponibles :")
        for entry in found.entries.values():
            print(f"  • {entry.describe()}")
    else:
        print("Aucun modèle disponible.")
    if found.upsamplers:
        print("\nEnrichissement du prompt (FLUX 3, « pup ») :")
        for up in found.upsamplers:
            print(f"  • {up.describe()}")
    loras = lora.scan(roots)
    usable = [f for f in loras.values() if f.problem is None]
    if usable:
        print("\nLoRA :")
        for f in usable:
            rank = f", rang {f.rank}" if f.rank else ""
            print(f"  • {f.name} — {f.base or 'modèle de base inconnu'}{rank}")
    ignored = list(found.ignored) + [(f.path, f.problem) for f in loras.values() if f.problem]
    if ignored:
        print("\nFichiers ignorés :")
        for path, reason in ignored:
            print(f"  • {path.name} : {reason}")
    return 0


def _cmd_hw(args: argparse.Namespace) -> int:
    profile = hardware_profile.detect(include_torch=not args.no_torch)
    print(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _parse_quant(value: str, components: tuple[str, ...]) -> dict[str, str]:
    """`auto` → {} ; `int8wo` → ce format pour tous ; `transformer=fp8dyn,…` → par composant."""
    if value == "auto":
        return {}
    if "=" not in value:
        pairs = {c: value for c in components}
    else:
        pairs = dict(p.split("=", 1) for p in value.split(","))
    for comp, fmt in pairs.items():
        if comp not in components:
            raise SystemExit(f"composant inconnu : {comp} (attendu : {', '.join(components)})")
        if fmt not in scheduler.FORMATS:
            raise SystemExit(f"format inconnu : {fmt} (attendu : {', '.join(scheduler.FORMATS)})")
        if fmt == "cpu" and comp not in scheduler.CPU_ONLY_COMPONENTS:
            raise SystemExit(f"{comp} ne peut pas tourner sur le CPU (seulement : "
                             f"{', '.join(scheduler.CPU_ONLY_COMPONENTS)})")
    return pairs


def model_roots(cfg) -> list[Path]:
    """Dossiers de modèles : `models.path` puis `models.extra_paths`."""
    return [cfg.models_path, *cfg.models_extra_paths]


def build_engine(args: argparse.Namespace, components: tuple[str, ...], model: str | None = None,
                 text_encoder: str | None = None):
    """Profil matériel → plan → moteur chargé, pour les composants demandés, avec
    l'encodeur de texte `text_encoder` (None : choix automatique du catalogue)."""
    from fresque.pipelines import flux2_klein
    from fresque.pipelines.sources import resolve

    cfg = load_config(args.config)
    profile = hardware_profile.detect()
    for w in profile.warnings:
        print(f"[!] {w}", file=sys.stderr)

    if model is None:  # modèle de la ligne de commande : son encodeur aussi
        model, text_encoder = args.model, text_encoder or getattr(args, "text_encoder", None)
    source = resolve(model, model_roots(cfg), cfg.models_path, text_encoder)
    encoder = getattr(source, "text_encoder_name", None)
    print(f"Modèle : {model}" + (f" (encodeur {encoder})" if encoder else ""))
    sizes = {c: s for c, s in source.sizes_mib().items() if c in components}
    quantizable = tuple(c for c in flux2_klein.QUANTIZABLE if c in components)

    gpu = profile.gpus[0] if profile.gpus and profile.gpus[0].torch_native else None
    plan = scheduler.plan_pipeline(
        sizes,
        vram_free_mib=gpu.vram_free_mib if gpu else None,
        cc=gpu.compute_capability if gpu else None,
        width=args.width,
        height=args.height,
        quantizable=quantizable,
        size_factors=flux2_klein.SIZE_FACTORS,
        forced=_parse_quant(args.quant, quantizable),
        ram_free_mib=profile.ram_available_mib,
        cpu_dtype="bf16" if str(hardware_profile.cpu_compute_dtype()) == "torch.bfloat16"
        else "fp32",
    )
    if args.memory != "auto":
        plan.strategy = args.memory
    print(f"Plan : {plan.describe()}")

    engine_class = flux2_klein.Flux2Klein
    if getattr(source, "family", "flux2") == "flux3":
        from fresque.pipelines.flux3_klein import Flux3Klein

        engine_class = Flux3Klein
    engine = engine_class(
        source, plan.strategy,
        formats=plan.formats,
        budget_mib=plan.budget_mib,
        cache_dir=None if args.no_cache else cfg.cache_path / "embeddings",
        quant_cache_dir=None if args.no_cache else cfg.cache_path / "quantized",
        vae_tile=plan.vae_tile,
        components=components,
    )
    quant = f" dont quantification {engine.quantize_s:.1f} s" if engine.quantize_s else ""
    if engine.from_cache:
        quant += f" | depuis le cache : {', '.join(engine.from_cache)}"
    print(f"Chargement : {engine.load_s:.1f} s{quant} | VRAM réelle (Mio) : {engine.sizes_mib}")
    engine.plan_text = plan.describe()  # suit le moteur : affiché pour le modèle chargé
    return cfg, profile, plan, engine


def _upsample(args: argparse.Namespace, prompt: str, images=(), size=(None, None)) -> str:
    """Prompt réécrit par le pup, qui est ensuite libéré (VRAM et RAM) avant FLUX."""
    import gc

    import torch

    from fresque.worker import UpsamplerError, default_upsampler

    cfg = load_config(args.config)
    try:
        upsampler = default_upsampler(model_roots(cfg), None if getattr(args, "no_cache", False)
                                      else cfg.cache_path / "quantized")
    except UpsamplerError as exc:
        raise SystemExit(str(exc)) from None
    text = upsampler(prompt, list(images), width=size[0], height=size[1])
    stats = upsampler.last_stats
    print(f"Prompt enrichi (pup : chargement {upsampler.load_s:.1f} s, réécriture "
          f"{stats['generate_s']:.1f} s, {stats['new_tokens']} jetons, "
          f"VRAM {upsampler.vram_mib} Mio) :\n{text}\n", file=sys.stderr)
    del upsampler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return text


def _cmd_upsample(args: argparse.Namespace) -> int:
    from PIL import Image

    images = [Image.open(p) for p in args.image]
    size = (None, None) if images else (args.width, args.height)
    print(_upsample(args, args.prompt, images, size))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from PIL.PngImagePlugin import PngInfo

    from fresque.pipelines import flux2_klein

    # Le pup passe avant le chargement du modèle : chacun a toute la VRAM pour lui.
    prompt = _upsample(args, args.prompt, size=(args.width, args.height)) \
        if args.enrichir else args.prompt
    cfg, _, plan, engine = build_engine(args, flux2_klein.COMPONENTS)
    res = engine.generate(
        prompt, width=args.width, height=args.height, steps=args.steps,
        guidance=args.guidance, seed=args.seed, runs=args.runs,
    )

    out_dir = cfg.outputs_path
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    params = {
        "prompt": args.prompt, "model": args.model, "text_encoder": args.text_encoder,
        "steps": args.steps,
        "guidance": args.guidance, "width": args.width, "height": args.height,
        "strategy": plan.strategy, "formats": plan.formats, "vae_tile": plan.vae_tile,
    }
    if args.enrichir:
        params |= {"enhance_prompt": True, "enhanced_prompt": prompt}
    for i, (image, t) in enumerate(zip(res.images, res.timings, strict=True)):
        seed = args.seed + i
        meta = PngInfo()
        meta.add_text("fresque", json.dumps({**params, "seed": seed}, ensure_ascii=False))
        path = out_dir / f"{stamp}_{seed}.png"
        image.save(path, pnginfo=meta)
        print(
            f"Image {i + 1}/{args.runs} : {t.total_s:.2f} s"
            f" (encodage {t.encode_s:.2f}{' cache' if t.encode_cached else ''},"
            f" débruitage {t.denoise_s:.2f}, VAE {t.decode_s:.2f},"
            f" dont transferts {t.transfer_s:.2f}) → {path}"
        )

    totals = [t.total_s for t in res.timings]
    warm = totals[1:]
    summary = {
        "strategy": plan.strategy,
        "load_s": round(res.load_s, 1),
        "first_s": round(totals[0], 2),
        "warm_mean_s": round(sum(warm) / len(warm), 2) if warm else None,
        "vram_peak_mib": res.vram_peak_mib,
        "vram_reserved_peak_mib": res.vram_reserved_peak_mib,
        "ram_peak_mib": res.ram_peak_mib,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def _cmd_image3d(args: argparse.Namespace) -> int:
    """Image → modèle 3D texturé (GLB) avec TRELLIS.2, sur cette machine."""
    import torch
    from PIL import Image

    from fresque.background import BackgroundRemover
    from fresque.trellis2.export import to_glb
    from fresque.trellis2.pipeline import Trellis2, WeightFiles

    cfg = load_config(args.config)
    roots = ([Path(p) for p in args.weights] if args.weights
             else [cfg.models_path, *cfg.models_extra_paths])
    weights = WeightFiles.find(roots)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    remover = BackgroundRemover(cfg.models_path / "background")
    pipe = Trellis2(weights, device=device, mask_fn=remover.mask)
    say = lambda s: print(f"  {s}…", flush=True)  # noqa: E731
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    result = pipe.run(Image.open(args.image), views=[Image.open(v) for v in args.view],
                      seed=args.seed, resolution=args.resolution, progress=say)
    out_dir = cfg.outputs_path
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{args.seed}.glb"
    export = to_glb(result, path, target_faces=args.faces, texture_size=args.texture, device=device,
                    normal_map=not args.no_relief, occlusion=not args.no_relief,
                    **({"max_hole": 0.0} if args.keep_holes else {}),
                    progress=say)
    summary = {
        "total_s": round(time.perf_counter() - t0, 1), "generation": result.timings,
        "export": export,
        "resolution": result.resolution,
        "vram_peak_mib": torch.cuda.max_memory_allocated() // 2**20 if device == "cuda" else None,
    }
    print(f"Modèle 3D → {path}")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def _cmd_coordinator(args: argparse.Namespace) -> int:
    import uvicorn

    from fresque.coordinator import create_app

    cfg = load_config(args.config)
    host = args.host or cfg.coordinator.host
    port = args.port or cfg.coordinator.port
    print(f"Coordinateur sur http://{host}:{port} (API : /docs)")
    print(f"Images enregistrées dans {cfg.outputs_path.resolve()}")
    uvicorn.run(create_app(workflows_dir=cfg.workflows_path, outputs_dir=cfg.outputs_path,
                           inputs_dir=cfg.inputs_path,
                           settings_file=cfg.cache_path / "settings.json",
                           update_root=Path.cwd() if cfg.update_check else None,
                           training_dir=cfg.training_path, config_path=args.config),
                host=host, port=port, log_level="warning",
                # Plus long que l'intervalle des battements de cœur : sinon le serveur
                # ferme la connexion au moment où le worker la réutilise (WinError 10053).
                timeout_keep_alive=30)
    return 0


def _coordinator_url(args: argparse.Namespace) -> str:
    if args.coordinator:
        return args.coordinator
    cfg = load_config(args.config)
    return f"http://127.0.0.1:{cfg.coordinator.port}"


def _make_worker(args: argparse.Namespace, coordinator_url: str):
    """Charge le moteur selon les rôles et prépare le worker (sans le lancer).

    Renvoie la liste des workers de la machine : le worker principal, et sa voie
    d'encodage s'il tient aussi d'autres rôles (le prompt suivant s'encode sur le CPU
    pendant que le GPU débruite)."""
    from fresque.protocol import StepKind, WorkerRegistration
    from fresque.upscale import find_models as find_upscalers
    from fresque.worker import (
        ROLE_COMPONENTS,
        GpuMonitor,
        Worker,
        default_trellis,
        default_upsampler,
    )

    roles = [StepKind(r) for r in args.roles.split(",")]
    # Seuls les composants des rôles tenus sont chargés et planifiés (le VAE reste
    # toujours présent en RAM : le débruitage utilise ses statistiques).
    components = tuple(ROLE_COMPONENTS[r] for r in StepKind
                       if r in roles and r in ROLE_COMPONENTS)
    if StepKind.FACE in roles or StepKind.UPSCALE in roles:
        # Détail du visage, raffinage de l'agrandissement : encodage, débruitage, décodage.
        components = tuple(ROLE_COMPONENTS.values())
    if importlib.util.find_spec("cv2") is None:
        for role in (StepKind.ANALYZE, StepKind.FACE):
            if role in roles:
                print(f"[!] OpenCV absent : pas d'étape {role} sur ce worker", file=sys.stderr)
                roles.remove(role)
    if StepKind.MATTE in roles and importlib.util.find_spec("onnxruntime") is None:
        print("[!] onnxruntime absent : pas de suppression d'arrière-plan sur ce worker",
              file=sys.stderr)
        roles.remove(StepKind.MATTE)
    if StepKind.MESH3D in roles and any(importlib.util.find_spec(m) is None
                                        for m in ("xatlas", "fast_simplification")):
        print("[!] extra « mesh3d » absent : pas de modèle 3D sur ce worker",
              file=sys.stderr)
        roles.remove(StepKind.MESH3D)
    cfg, profile, plan, engine = build_engine(args, components)
    reg = WorkerRegistration(
        name=args.name or platform.node(),
        roles=roles,
        model=args.model,
        plan=plan.describe(),
        hardware={
            "cpu": profile.cpu_model,
            "gpu": profile.gpus[0].name if profile.gpus else None,
            "tier": profile.tier,
        },
        shared=args.shared,
        host=platform.node(),
    )
    from fresque import catalog, lora

    def available_models() -> dict[str, list[str]]:
        """Modèles présents et, pour chacun, les encodeurs de texte au choix."""
        found = {name: entry.text_encoder_names()
                 for name, entry in catalog.scan(model_roots(cfg)).entries.items()}
        found.setdefault(args.model, [])
        return found

    worker = Worker(
        coordinator_url, reg, engine, monitor=GpuMonitor(),
        # Durées mesurées par modèle, conservées d'un démarrage à l'autre.
        estimates_file=cfg.cache_path / "workers" / f"{reg.name}.json",
        # Un autre modèle demandé : chargé à la demande, avec son propre plan.
        engine_factory=lambda model, text_encoder=None: build_engine(
            args, components, model=model, text_encoder=text_encoder)[3],
        models_provider=available_models,
        analyzer_factory=lambda: _face_analyzer(cfg),
        remover_factory=lambda: _background_remover(cfg),
        body_factory=lambda remover: _body_estimator(cfg, remover),
        mesh3d_factory=lambda: default_trellis(model_roots(cfg)),
        upsampler_factory=lambda: default_upsampler(model_roots(cfg),
                                                    cfg.cache_path / "quantized"),
        upscalers_provider=lambda: find_upscalers(model_roots(cfg)),
        loras_provider=lambda: {n: f for n, f in lora.scan(model_roots(cfg)).items()
                                if f.problem is None},
    )
    worker.gate.text_encoder = getattr(args, "text_encoder", None)  # celui du moteur
    print(f"Worker {reg.name} → {worker.base} (rôles : {args.roles}"
          f"{', poste partagé' if args.shared else ''})")
    workers = [worker]
    gpu_roles = {StepKind.DENOISE, StepKind.DECODE} & set(roles)
    if StepKind.ENCODE in roles and gpu_roles and not args.no_encode_lane:
        lane = worker.encoder_lane(
            estimates_file=cfg.cache_path / "workers" / f"{reg.name}.encodage.json")
        where = "sur le CPU, en parallèle du GPU" if getattr(
            engine, "text_encoder_on_cpu", False) else "sur le GPU, entre deux étapes"
        print(f"Voie d'encodage {lane.reg.name} ({where} pour ce modèle)")
        workers.append(lane)
    return workers


def _face_analyzer(cfg):
    from fresque.faces import FaceAnalyzer

    return FaceAnalyzer(cfg.models_path / "faces")


def _background_remover(cfg):
    from fresque.background import BackgroundRemover

    return BackgroundRemover(cfg.models_path / "background")


def _body_estimator(cfg, remover=None):
    from fresque.body import BodyEstimator, find_checkpoint
    from fresque.worker import MISSING_BODY_MODEL

    ckpt = find_checkpoint(cfg.models_path, cfg.models_extra_paths)
    if ckpt is None:
        raise ValueError(MISSING_BODY_MODEL)
    return BodyEstimator(ckpt, cfg.models_path, remover=remover)


def _run_workers(workers) -> None:
    """Lance les voies secondaires en arrière-plan et le worker principal ici."""
    import threading

    for lane in workers[1:]:
        threading.Thread(target=lane.run, name=f"worker-{lane.reg.name}", daemon=True).start()
    workers[0].run()


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    # Une ligne par requête HTTP des workers (attente, battement de cœur…) : trop bavard.
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _cmd_worker(args: argparse.Namespace) -> int:
    import threading

    from fresque.machines import MachineAgent

    _setup_logging()
    url = _coordinator_url(args)
    workers = _make_worker(args, url)
    # Agent : l'application peut piloter cette machine (entraîner un LoRA ici, choisir
    # un dossier d'images, copier des modèles), toujours en mode pull.
    agent = MachineAgent(url, load_config(args.config), args.config)
    threading.Thread(target=agent.run, name="agent", daemon=True).start()
    try:
        _run_workers(workers)
    except KeyboardInterrupt:
        agent.stop()
        for w in workers:
            w.stop()
    return 0


def _open_when_ready(url: str, timeout_s: float = 60.0) -> None:
    """Ouvre l'éditeur dans le navigateur dès que l'application répond."""
    import time
    import urllib.request
    import webbrowser

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "v1/workers", timeout=2):
                break
        except OSError:
            time.sleep(0.5)
    webbrowser.open(url)


def _cmd_serve(args: argparse.Namespace) -> int:
    """L'application complète dans un seul processus : coordinateur (API) et worker
    local. Les autres machines la rejoignent avec `fresque worker --coordinator`."""
    import threading

    import uvicorn

    from fresque.coordinator import create_app

    _setup_logging()
    cfg = load_config(args.config)
    host = args.host or cfg.coordinator.host
    port = args.port or cfg.coordinator.port
    if not args.no_worker:
        # Le moteur se charge en arrière-plan : l'API répond tout de suite, et le
        # worker local s'enregistre dès que ses modèles sont prêts.
        def local_worker():
            try:
                _run_workers(_make_worker(args, f"http://127.0.0.1:{port}"))
            except Exception:
                logging.getLogger("fresque").exception("le worker local s'est arrêté")

        threading.Thread(target=local_worker, name="worker-local", daemon=True).start()
    shown = "localhost" if host in ("0.0.0.0", "127.0.0.1") else host
    if args.open:
        threading.Thread(target=_open_when_ready, args=(f"http://{shown}:{port}/",),
                         daemon=True).start()
    print(f"Fresque sur http://{shown}:{port} (API : /docs)"
          f"{'' if host == '127.0.0.1' else ' — accessible depuis le réseau local'}")
    print(f"Images enregistrées dans {cfg.outputs_path.resolve()}")
    uvicorn.run(create_app(workflows_dir=cfg.workflows_path, outputs_dir=cfg.outputs_path,
                           inputs_dir=cfg.inputs_path,
                           settings_file=cfg.cache_path / "settings.json",
                           update_root=Path.cwd() if cfg.update_check else None,
                           training_dir=cfg.training_path, config_path=args.config),
                host=host, port=port, log_level="warning",
                # Plus long que l'intervalle des battements de cœur : sinon le serveur
                # ferme la connexion au moment où le worker la réutilise (WinError 10053).
                timeout_keep_alive=30)
    return 0


def _cmd_submit(args: argparse.Namespace) -> int:
    import httpx

    from fresque.protocol import API_PREFIX, GenerateRequest, JobView, State

    base = _coordinator_url(args).rstrip("/")
    prompts = args.prompt
    out_dir = Path(args.out or load_config(args.config).outputs_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with httpx.Client(base_url=base, timeout=httpx.Timeout(30, read=90)) as http:
        ids = []
        for i in range(args.count):
            req = GenerateRequest(
                prompt=prompts[i % len(prompts)], model=args.model,
                text_encoder=args.text_encoder, width=args.width,
                height=args.height, steps=args.steps, guidance=args.guidance,
                seed=args.seed + i, enhance_prompt=args.enrichir,
            )
            r = http.post(f"{API_PREFIX}/jobs", json=req.model_dump())
            r.raise_for_status()
            ids.append(r.json()["id"])
        print(f"{len(ids)} demande(s) envoyée(s) à {base}")
        failures = 0
        for job_id in ids:
            while True:
                job = JobView.model_validate(
                    http.get(f"{API_PREFIX}/jobs/{job_id}", params={"wait": 60}).json()
                )
                if job.state in (State.DONE, State.FAILED):
                    break
            steps = ", ".join(
                f"{t.kind.value} {t.worker} {t.duration_s:.2f}s" for t in job.tasks
                if t.duration_s is not None
            )
            if job.state == State.FAILED:
                failures += 1
                print(f"  {job_id} : ÉCHEC {job.error}")
                continue
            path = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}_{job_id}.png"
            path.write_bytes(http.get(job.image_url).content)
            print(f"  {job_id} : {job.finished_at - job.created_at:.2f} s ({steps}) → {path}")
            if job.request.enhanced_prompt:
                print(f"    prompt enrichi : {job.request.enhanced_prompt}")
    total = time.perf_counter() - t0
    print(json.dumps({"images": args.count - failures, "failures": failures,
                      "total_s": round(total, 2),
                      "per_image_s": round(total / max(1, args.count), 2)}))
    return 1 if failures else 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from fresque import mcp_server

    # Le client MCP lance la commande depuis n'importe quel dossier : la configuration
    # et le dossier des images se cherchent aussi à la racine de Fresque.
    root = Path(__file__).resolve().parents[2]
    config = args.config
    if not config and not any(Path(p).is_file() for p in DEFAULT_PATHS):
        config = next((str(root / p) for p in DEFAULT_PATHS if (root / p).is_file()), None)
    cfg = load_config(config)
    base = args.coordinator or f"http://127.0.0.1:{cfg.coordinator.port}"
    outputs = Path(cfg.outputs_path)
    if not outputs.is_absolute():
        outputs = (Path(config).resolve().parent if config else Path.cwd()) / outputs
    return mcp_server.main(base, Path(args.dir).resolve(), outputs, args.max_wait)


def _add_generation_args(p: argparse.ArgumentParser) -> None:
    from fresque.pipelines.flux2_klein import DEFAULT_GUIDANCE, DEFAULT_STEPS, MODEL_4B

    p.add_argument("--model", default=MODEL_4B)
    p.add_argument("--text-encoder", default=None,
                   help="encodeur de texte (nom d'un fichier de text_encoders/ compatible "
                   "avec le modèle, voir `fresque models`) ; défaut : choix automatique")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE)
    p.add_argument("--seed", type=int, default=0)


def _add_enrich_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--enrichir", "--enhance", action="store_true",
                   help="réécrire d'abord le prompt avec le « prompt upsampler » de FLUX 3 "
                   "(pup, voir `fresque models`) : légende détaillée en anglais")


def _add_engine_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--no-cache", action="store_true",
        help="ne pas utiliser les caches disque (embeddings, poids quantifiés)",
    )
    p.add_argument(
        "--memory", default="auto", choices=("auto", *scheduler.STRATEGIES),
        help="stratégie mémoire (défaut : choisie selon la VRAM libre)",
    )
    p.add_argument(
        "--quant", default="auto",
        help="quantification : auto (défaut), un format pour tout ("
        + "|".join(scheduler.FORMATS)
        + ") ou par composant, ex. transformer=fp8dyn,text_encoder=bf16 ;"
        " text_encoder=cpu place l'encodeur sur le CPU (BF16 ou FP32 selon le processeur)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fresque", description="Moteur de génération Fresque")
    parser.add_argument("--config", help="fichier de configuration (défaut : config.local.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    md = sub.add_parser("models", help="liste les modèles trouvés dans les dossiers")
    md.set_defaults(func=_cmd_models)

    hw = sub.add_parser("hw", help="affiche le profil matériel")
    hw.add_argument("--no-torch", action="store_true", help="ne pas importer PyTorch")
    hw.set_defaults(func=_cmd_hw)

    gen = sub.add_parser("generate", help="génère une image sur cette machine")
    gen.add_argument("prompt")
    _add_generation_args(gen)
    gen.add_argument("--runs", type=int, default=1, help="nombre d'images (graines successives)")
    _add_enrich_arg(gen)
    _add_engine_args(gen)
    gen.set_defaults(func=_cmd_generate)

    i3d = sub.add_parser("image3d",
                         help="crée un modèle 3D texturé (GLB) depuis une image (TRELLIS.2)")
    i3d.add_argument("image")
    i3d.add_argument("--view", action="append", default=[],
                     help="autre photo du même objet (de dos, de côté…) ; jusqu'à 3")
    i3d.add_argument("--seed", type=int, default=42)
    i3d.add_argument("--resolution", type=int, default=1024, choices=[1024, 1536],
                     help="résolution de la grille de voxels (1536 : plus fin, plus lent)")
    i3d.add_argument("--faces", type=int, default=200_000, help="nombre de faces du maillage final")
    i3d.add_argument("--texture", type=int, default=2048, choices=[1024, 2048, 4096],
                     help="taille des textures")
    i3d.add_argument("--no-relief", action="store_true",
                     help="sans carte de normales ni occlusion ambiante (GLB plus léger)")
    i3d.add_argument("--keep-holes", action="store_true",
                     help="ne pas boucher les petits trous du maillage")
    i3d.add_argument("--weights", action="append",
                     help="dossier des poids TRELLIS.2 (défaut : dossiers des modèles)")
    i3d.set_defaults(func=_cmd_image3d)

    def add_worker_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--name", help="nom du worker (défaut : nom de la machine)")
        p.add_argument("--roles", default="encode,denoise,decode,analyze,matte,face,mesh3d,upscale",
                       help="étapes acceptées, parmi encode,denoise,decode,analyze"
                       " (analyse des visages),matte (suppression de l'arrière-plan),"
                       "face (détail du visage),mesh3d (image → modèle 3D),"
                       "upscale (agrandissement)")
        p.add_argument("--shared", action="store_true",
                       help="poste partagé : pause quand une autre application occupe le GPU")
        p.add_argument("--no-encode-lane", action="store_true",
                       help="encoder les prompts dans le worker principal, sans voie séparée")
        _add_generation_args(p)  # --width/--height : résolution maximale prévue
        _add_engine_args(p)

    sv = sub.add_parser("serve", help="lance l'application (coordinateur + worker local)")
    sv.add_argument("--host", help="adresse d'écoute (défaut : configuration, tout le réseau)")
    sv.add_argument("--port", type=int, help="port (défaut : configuration)")
    sv.add_argument("--no-worker", action="store_true",
                    help="ne pas calculer sur cette machine (coordination seule)")
    sv.add_argument("--open", action="store_true",
                    help="ouvrir l'éditeur dans le navigateur une fois l'application prête")
    add_worker_args(sv)
    sv.set_defaults(func=_cmd_serve)

    co = sub.add_parser("coordinator", help="coordinateur seul (équivaut à serve --no-worker)")
    co.add_argument("--host", help="adresse d'écoute (défaut : configuration)")
    co.add_argument("--port", type=int, help="port (défaut : configuration)")
    co.set_defaults(func=_cmd_coordinator)

    wk = sub.add_parser("worker", help="rejoint une application Fresque comme worker")
    wk.add_argument("--coordinator", help="URL de l'application Fresque (ex. http://pc:8420)")
    add_worker_args(wk)
    wk.set_defaults(func=_cmd_worker)

    up = sub.add_parser("update", help="cherche une nouvelle version sur GitHub (--apply : "
                                       "l'installer)")
    up.add_argument("--apply", action="store_true", help="installer la mise à jour")
    up.set_defaults(func=lambda a: __import__("fresque.update").update.main(
        ["--apply"] if a.apply else []))

    sb = sub.add_parser("submit", help="envoie des demandes au coordinateur")
    sb.add_argument("prompt", nargs="+", help="un ou plusieurs prompts (utilisés à tour de rôle)")
    sb.add_argument("--coordinator", help="URL du coordinateur")
    sb.add_argument("--count", type=int, default=1, help="nombre d'images")
    sb.add_argument("--out", help="dossier de sortie (défaut : configuration)")
    _add_enrich_arg(sb)
    _add_generation_args(sb)
    sb.set_defaults(func=_cmd_submit)

    up = sub.add_parser("upsample", help="réécrit un prompt avec le « prompt upsampler » "
                        "de FLUX 3 (pup), sans générer d'image")
    up.add_argument("prompt")
    up.add_argument("--image", action="append", default=[],
                    help="image de référence (édition, mode i2i) ; à répéter, jusqu'à 10")
    up.add_argument("--width", type=int, default=1024, help="largeur visée (mode t2i)")
    up.add_argument("--height", type=int, default=1024, help="hauteur visée (mode t2i)")
    up.add_argument("--no-cache", action="store_true",
                    help="ne pas utiliser le cache des poids quantifiés")
    up.set_defaults(func=_cmd_upsample)

    tl = sub.add_parser("train-lora", help="entraîne un LoRA FLUX 3 Image Klein sur un "
                        "dossier d'images (descriptions par le pup, puis entraînement)")
    tl.add_argument("dossier", nargs="?", help="dossier des images (nouveau projet, ou "
                    "nouveau dossier d'un projet existant)")
    tl.add_argument("--nom", required=True, help="nom du projet et du LoRA produit "
                    "(models/loras/<nom>.safetensors)")
    tl.add_argument("--declencheur", help="mot déclencheur mis en tête des descriptions")
    tl.add_argument("--descriptions", choices=["detail", "sujet"],
                    help="sujet (défaut) : personnage ou objet, dont l'apparence n'est pas "
                         "décrite mais portée par le mot déclencheur ; detail : description "
                         "complète de chaque image (style)")
    tl.add_argument("--preset", choices=["rapide", "equilibre", "qualite"],
                    help="préréglage : rapide (512 px, 1000 pas, rang 16), equilibre "
                         "(768 px, 1500 pas, rang 32, défaut), qualite (1024 px, 2000 pas)")
    tl.add_argument("--pas", type=int, help="nombre de pas d'entraînement")
    tl.add_argument("--rang", type=int, help="rang du LoRA")
    tl.add_argument("--resolution", type=int, choices=[512, 768, 1024],
                    help="résolution des seaux d'images")
    tl.add_argument("--lr", type=float, help="taux d'apprentissage (défaut 1e-4)")
    tl.add_argument("--echantillons", type=int, metavar="N",
                    help="échantillons tous les N pas (0 : aucun)")
    tl.add_argument("--action", choices=["all", "caption", "train"], default="all",
                    help="all : décrire les images sans description puis entraîner "
                         "(défaut) ; caption : décrire seulement ; train : entraîner seulement")
    tl.add_argument("--redecrire", action="store_true",
                    help="décrire à nouveau toutes les images cochées")
    tl.add_argument("--recommencer", action="store_true",
                    help="repartir de zéro au lieu de reprendre la dernière sauvegarde")
    tl.add_argument("--serveur", help="URL de l'application Fresque à mettre en pause "
                    "pendant le travail (défaut : http://127.0.0.1:<port configuré> ; "
                    "« aucun » pour ne pas la contacter)")
    tl.add_argument("--racine", help="dossier des projets (défaut : training.path)")
    tl.add_argument("--sortie", help="dossier du LoRA produit (défaut : models/loras)")
    tl.set_defaults(func=_cmd_train_lora)

    mc = sub.add_parser("mcp", help="serveur MCP (stdio) : les outils de Fresque pour un "
                                    "agent (Claude Code, Claude Desktop…)")
    mc.add_argument("--coordinator", help="URL de l'application Fresque "
                                          "(défaut : http://127.0.0.1:<port configuré>)")
    mc.add_argument("--dir", default=".",
                    help="dossier de base des chemins relatifs donnés par l'agent "
                         "(défaut : dossier courant)")
    mc.add_argument("--max-wait", type=float, metavar="S",
                    help="attente maximale d'un appel, en secondes : au-delà, l'outil "
                         "rend l'identifiant à passer à get_result (clients qui coupent "
                         "les appels longs, comme Claudio : 100)")
    mc.set_defaults(func=_cmd_mcp)
    return parser


def _cmd_train_lora(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from fresque.training.dataset import PRESETS, Settings, open_project
    from fresque.training.trainer import Trainer, read_status

    _setup_logging()
    cfg = load_config(args.config)
    try:
        directory, project = open_project(Path(args.racine) if args.racine
                                          else cfg.training_path, args.nom, args.dossier)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    settings = asdict(project.settings)
    if args.preset:
        settings |= PRESETS[args.preset]
    for key, value in (("steps", args.pas), ("rank", args.rang),
                       ("resolution", args.resolution), ("learning_rate", args.lr),
                       ("sample_every", args.echantillons)):
        if value is not None:
            settings[key] = value
    project.settings = Settings.from_dict(settings)
    if args.declencheur is not None:
        project.trigger = args.declencheur.strip()
    if args.descriptions:
        project.caption_mode = "subject" if args.descriptions == "sujet" else "detail"
    project.save(directory)
    selected = project.selected()
    print(f"Projet {project.name} : {len(selected)} image(s) cochée(s) sur "
          f"{len(project.images)} dans {project.folder}")
    s = project.settings
    print(f"Réglages : {s.resolution} px, {s.steps} pas, rang {s.rank}, "
          f"taux {s.learning_rate:g}" + (f", déclencheur « {project.trigger} »"
                                         if project.trigger else ""))
    server = args.serveur or f"http://127.0.0.1:{cfg.coordinator.port}"
    trainer = Trainer(directory, models_dir=cfg.models_path, roots=model_roots(cfg),
                      cache_dir=cfg.cache_path, lora_dir=args.sortie,
                      server=None if server.lower() in ("aucun", "none") else server)
    code = trainer.run(args.action, only_missing=not args.redecrire,
                       resume=not args.recommencer)
    status = read_status(directory) or {}
    if status.get("state") == "done" and args.action != "caption":
        print(f"LoRA prêt : {trainer.lora_path} ({status.get('s_per_step', 0):.2f} s/pas, "
              f"pic de VRAM {status.get('vram_peak_mib')} Mio)")
    elif status.get("state") == "error":
        print(f"Échec : {status.get('message')}", file=sys.stderr)
    elif status.get("state") == "stopped":
        print("Arrêté : relancer la même commande pour reprendre.")
    return code


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Point d'entrée en ligne de commande : `fresque <commande>`.

  hw           profil matériel
  generate     génération locale (une machine)
  serve        lance l'application : coordinateur (API) + worker local
  worker       rejoint une application Fresque comme worker
  coordinator  coordinateur seul, sans calcul local
  submit       envoie des demandes à l'application et récupère les images
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

from fresque import hardware_profile, scheduler
from fresque.config import load_config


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


def build_engine(args: argparse.Namespace, components: tuple[str, ...]):
    """Profil matériel → plan → moteur chargé, pour les composants demandés."""
    from fresque.pipelines import flux2_klein

    cfg = load_config(args.config)
    profile = hardware_profile.detect()
    for w in profile.warnings:
        print(f"[!] {w}", file=sys.stderr)

    print(f"Modèle : {args.model} (dossier {cfg.models_path})")
    model_dir = flux2_klein.ensure_downloaded(args.model, cfg.models_path)
    sizes = {c: s for c, s in flux2_klein.component_sizes_mib(model_dir).items()
             if c in components}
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
    )
    if args.memory != "auto":
        plan.strategy = args.memory
    print(f"Plan : {plan.describe()}")

    engine = flux2_klein.Flux2Klein(
        model_dir, plan.strategy,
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
    return cfg, profile, plan, engine


def _cmd_generate(args: argparse.Namespace) -> int:
    from PIL.PngImagePlugin import PngInfo

    from fresque.pipelines import flux2_klein

    cfg, _, plan, engine = build_engine(args, flux2_klein.COMPONENTS)
    res = engine.generate(
        args.prompt, width=args.width, height=args.height, steps=args.steps,
        guidance=args.guidance, seed=args.seed, runs=args.runs,
    )

    out_dir = cfg.outputs_path
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    params = {
        "prompt": args.prompt, "model": args.model, "steps": args.steps,
        "guidance": args.guidance, "width": args.width, "height": args.height,
        "strategy": plan.strategy, "formats": plan.formats, "vae_tile": plan.vae_tile,
    }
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


def _cmd_coordinator(args: argparse.Namespace) -> int:
    import uvicorn

    from fresque.coordinator import create_app

    cfg = load_config(args.config)
    host = args.host or cfg.coordinator.host
    port = args.port or cfg.coordinator.port
    print(f"Coordinateur sur http://{host}:{port} (API : /docs)")
    print(f"Images enregistrées dans {cfg.outputs_path.resolve()}")
    uvicorn.run(create_app(workflows_dir=cfg.workflows_path, outputs_dir=cfg.outputs_path),
                host=host, port=port, log_level="warning")
    return 0


def _coordinator_url(args: argparse.Namespace) -> str:
    if args.coordinator:
        return args.coordinator
    cfg = load_config(args.config)
    return f"http://127.0.0.1:{cfg.coordinator.port}"


def _make_worker(args: argparse.Namespace, coordinator_url: str):
    """Charge le moteur selon les rôles et prépare le worker (sans le lancer)."""
    import hashlib

    from fresque.protocol import StepKind, WorkerRegistration
    from fresque.worker import ROLE_COMPONENTS, GpuMonitor, Worker

    roles = [StepKind(r) for r in args.roles.split(",")]
    # Seuls les composants des rôles tenus sont chargés et planifiés (le VAE reste
    # toujours présent en RAM : le débruitage utilise ses statistiques).
    components = tuple(ROLE_COMPONENTS[r] for r in StepKind if r in roles)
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
    )
    # Les durées dépendent du plan (formats, placement) : un fichier par plan.
    plan_tag = hashlib.sha256(plan.describe().split(" | ")[0].encode()).hexdigest()[:10]
    estimates_file = cfg.cache_path / "workers" / f"{reg.name}-{plan_tag}.json"
    worker = Worker(coordinator_url, reg, engine, monitor=GpuMonitor(),
                    estimates_file=estimates_file)
    print(f"Worker {reg.name} → {worker.base} (rôles : {args.roles}"
          f"{', poste partagé' if args.shared else ''})")
    return worker


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")


def _cmd_worker(args: argparse.Namespace) -> int:
    _setup_logging()
    worker = _make_worker(args, _coordinator_url(args))
    try:
        worker.run()
    except KeyboardInterrupt:
        worker.stop()
    return 0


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
                _make_worker(args, f"http://127.0.0.1:{port}").run()
            except Exception:
                logging.getLogger("fresque").exception("le worker local s'est arrêté")

        threading.Thread(target=local_worker, name="worker-local", daemon=True).start()
    shown = "localhost" if host in ("0.0.0.0", "127.0.0.1") else host
    print(f"Fresque sur http://{shown}:{port} (API : /docs)"
          f"{'' if host == '127.0.0.1' else ' — accessible depuis le réseau local'}")
    print(f"Images enregistrées dans {cfg.outputs_path.resolve()}")
    uvicorn.run(create_app(workflows_dir=cfg.workflows_path, outputs_dir=cfg.outputs_path),
                host=host, port=port, log_level="warning")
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
                prompt=prompts[i % len(prompts)], model=args.model, width=args.width,
                height=args.height, steps=args.steps, guidance=args.guidance,
                seed=args.seed + i,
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
    total = time.perf_counter() - t0
    print(json.dumps({"images": args.count - failures, "failures": failures,
                      "total_s": round(total, 2),
                      "per_image_s": round(total / max(1, args.count), 2)}))
    return 1 if failures else 0


def _add_generation_args(p: argparse.ArgumentParser) -> None:
    from fresque.pipelines.flux2_klein import DEFAULT_GUIDANCE, DEFAULT_STEPS, MODEL_4B

    p.add_argument("--model", default=MODEL_4B)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE)
    p.add_argument("--seed", type=int, default=0)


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
        " text_encoder=cpu place l'encodeur sur le CPU (FP32)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fresque", description="Moteur de génération Fresque")
    parser.add_argument("--config", help="fichier de configuration (défaut : config.local.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    hw = sub.add_parser("hw", help="affiche le profil matériel")
    hw.add_argument("--no-torch", action="store_true", help="ne pas importer PyTorch")
    hw.set_defaults(func=_cmd_hw)

    gen = sub.add_parser("generate", help="génère une image sur cette machine")
    gen.add_argument("prompt")
    _add_generation_args(gen)
    gen.add_argument("--runs", type=int, default=1, help="nombre d'images (graines successives)")
    _add_engine_args(gen)
    gen.set_defaults(func=_cmd_generate)

    def add_worker_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--name", help="nom du worker (défaut : nom de la machine)")
        p.add_argument("--roles", default="encode,denoise,decode",
                       help="étapes acceptées, parmi encode,denoise,decode")
        p.add_argument("--shared", action="store_true",
                       help="poste partagé : pause quand une autre application occupe le GPU")
        _add_generation_args(p)  # --width/--height : résolution maximale prévue
        _add_engine_args(p)

    sv = sub.add_parser("serve", help="lance l'application (coordinateur + worker local)")
    sv.add_argument("--host", help="adresse d'écoute (défaut : configuration, tout le réseau)")
    sv.add_argument("--port", type=int, help="port (défaut : configuration)")
    sv.add_argument("--no-worker", action="store_true",
                    help="ne pas calculer sur cette machine (coordination seule)")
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

    sb = sub.add_parser("submit", help="envoie des demandes au coordinateur")
    sb.add_argument("prompt", nargs="+", help="un ou plusieurs prompts (utilisés à tour de rôle)")
    sb.add_argument("--coordinator", help="URL du coordinateur")
    sb.add_argument("--count", type=int, default=1, help="nombre d'images")
    sb.add_argument("--out", help="dossier de sortie (défaut : configuration)")
    _add_generation_args(sb)
    sb.set_defaults(func=_cmd_submit)
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Point d'entrée en ligne de commande : `fresque <commande>`."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from fresque import hardware_profile, scheduler
from fresque.config import load_config


def _cmd_hw(args: argparse.Namespace) -> int:
    profile = hardware_profile.detect(include_torch=not args.no_torch)
    print(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from PIL.PngImagePlugin import PngInfo

    from fresque.pipelines import flux2_klein

    cfg = load_config(args.config)
    profile = hardware_profile.detect()
    for w in profile.warnings:
        print(f"[!] {w}", file=sys.stderr)

    print(f"Modèle : {args.model} (dossier {cfg.models_path})")
    model_dir = flux2_klein.ensure_downloaded(args.model, cfg.models_path)
    sizes = flux2_klein.component_sizes_mib(model_dir)

    gpu = profile.gpus[0] if profile.gpus and profile.gpus[0].torch_native else None
    plan = scheduler.plan_pipeline(
        sizes,
        vram_free_mib=gpu.vram_free_mib if gpu else None,
        cc=gpu.compute_capability if gpu else None,
        width=args.width,
        height=args.height,
        quantizable=flux2_klein.QUANTIZABLE,
        size_factors=flux2_klein.SIZE_FACTORS,
        forced=_parse_quant(args.quant, flux2_klein.QUANTIZABLE),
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
    )
    quant = f" dont quantification {engine.quantize_s:.1f} s" if engine.quantize_s else ""
    if engine.from_cache:
        quant += f" | depuis le cache : {', '.join(engine.from_cache)}"
    print(f"Chargement : {engine.load_s:.1f} s{quant} | VRAM réelle (Mio) : {engine.sizes_mib}")
    strategy = plan.strategy
    res = engine.generate(
        args.prompt,
        width=args.width,
        height=args.height,
        steps=args.steps,
        guidance=args.guidance,
        seed=args.seed,
        runs=args.runs,
    )

    out_dir = cfg.outputs_path
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    params = {
        "prompt": args.prompt, "model": args.model, "steps": args.steps,
        "guidance": args.guidance, "width": args.width, "height": args.height,
        "strategy": strategy, "formats": plan.formats, "vae_tile": plan.vae_tile,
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
        "strategy": strategy,
        "load_s": round(res.load_s, 1),
        "first_s": round(totals[0], 2),
        "warm_mean_s": round(sum(warm) / len(warm), 2) if warm else None,
        "vram_peak_mib": res.vram_peak_mib,
        "vram_reserved_peak_mib": res.vram_reserved_peak_mib,
        "ram_peak_mib": res.ram_peak_mib,
    }
    print(json.dumps(summary, ensure_ascii=False))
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


def build_parser() -> argparse.ArgumentParser:
    from fresque.pipelines.flux2_klein import DEFAULT_GUIDANCE, DEFAULT_STEPS, MODEL_4B

    parser = argparse.ArgumentParser(prog="fresque", description="Moteur de génération Fresque")
    parser.add_argument("--config", help="fichier de configuration (défaut : config.local.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    hw = sub.add_parser("hw", help="affiche le profil matériel")
    hw.add_argument("--no-torch", action="store_true", help="ne pas importer PyTorch")
    hw.set_defaults(func=_cmd_hw)

    gen = sub.add_parser("generate", help="génère une image (FLUX.2 Klein)")
    gen.add_argument("prompt")
    gen.add_argument("--model", default=MODEL_4B)
    gen.add_argument("--width", type=int, default=1024)
    gen.add_argument("--height", type=int, default=1024)
    gen.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    gen.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE)
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--runs", type=int, default=1, help="nombre d'images (graines successives)")
    gen.add_argument(
        "--no-cache", action="store_true",
        help="ne pas utiliser les caches disque (embeddings, poids quantifiés)",
    )
    gen.add_argument(
        "--memory", default="auto", choices=("auto", *scheduler.STRATEGIES),
        help="stratégie mémoire (défaut : choisie selon la VRAM libre)",
    )
    gen.add_argument(
        "--quant", default="auto",
        help="quantification : auto (défaut), un format pour tout ("
        + "|".join(scheduler.FORMATS)
        + ") ou par composant, ex. transformer=fp8dyn,text_encoder=bf16 ;"
        " text_encoder=cpu place l'encodeur sur le CPU (FP32)",
    )
    gen.set_defaults(func=_cmd_generate)
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

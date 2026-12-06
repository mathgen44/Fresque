"""Construit la version portable de Fresque pour Windows.

Le dossier produit contient son propre Python (python-build-standalone, fourni par uv),
toutes les dépendances (PyTorch CUDA compris) et un lanceur `Fresque.bat`. Il se
décompresse n'importe où et se lance sans rien installer : ni Python, ni uv.

    uv run python scripts/build_portable.py --out C:/build           # dossier seul
    uv run python scripts/build_portable.py --out C:/build --archive  # + archive 7z

Le PyTorch CUDA 13.2 fonctionne aussi sans GPU NVIDIA (sur le processeur, lentement) :
une seule version portable suffit.

Prérequis sur la machine de construction : uv, et 7-Zip pour `--archive`.
Seul l'outil de construction a besoin d'Internet ; la version portable télécharge
ensuite le modèle (Hugging Face) au premier lancement.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORTABLE = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
    "tool"]["fresque"]["portable"]
EXTRAS = PORTABLE["extras"]
SEVEN_ZIP = [r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"]
# Fichiers du dépôt copiés à côté du lanceur.
DOCS = ["README.md", "README.fr.md", "LICENSE", "config.example.yaml"]

LAUNCHER = r"""@echo off
rem Fresque portable : double-cliquer pour lancer l'application, puis utiliser
rem l'editeur qui s'ouvre dans le navigateur (http://localhost:8420).
rem   Fresque.bat              l'application (coordinateur + calcul sur ce PC)
rem   Fresque.bat hw           profil materiel
rem   Fresque.bat models       modeles et LoRA trouves dans models\
setlocal
cd /d "%~dp0"
chcp 65001 >nul
rem Python embarque, isole de toute installation de Python du systeme.
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "HF_HOME=%~dp0models\huggingface"
if "%~1"=="" goto app
"%~dp0python\python.exe" -m fresque.cli %*
exit /b

:app
rem L'application s'arrete avec le code 3 quand l'editeur demande une mise a jour :
rem celle-ci est installee (application arretee), puis l'application relancee.
setlocal EnableDelayedExpansion
set "FRESQUE_LAUNCHER=1"
set "OPEN=--open"
for /l %%i in (0,0,1) do (
    "%~dp0python\python.exe" -m fresque.cli serve --shared !OPEN!
    if "!errorlevel!"=="3" (
        "%~dp0python\python.exe" -m fresque.update --apply --if-pending
        set "OPEN="
    ) else (
        pause
        exit /b 0
    )
)
"""

README_TXT = """Fresque {version} — version portable pour Windows
=====================================================

1. Double-cliquer sur Fresque.bat.
2. L'éditeur s'ouvre dans le navigateur (http://localhost:8420).

Rien n'est installé sur le PC : tout est dans ce dossier (Python et dépendances
compris). Pour désinstaller, supprimer le dossier.

- Modèles : déposer les fichiers dans models\\ (voir README.fr.md). Sans modèle,
  FLUX.2 Klein 4B est téléchargé à la première génération (~16 Go).
- LoRA : models\\loras\\
- Images produites : outputs\\
- Configuration facultative : copier config.example.yaml en config.local.yaml.
- GPU NVIDIA conseillé (pilote 580 ou plus récent) ; sans GPU, le calcul se fait
  sur le processeur, très lentement.

Documentation : README.fr.md (français), README.md (English)
Code source : https://github.com/mathgen44/Fresque — licence MIT
"""


def run(*cmd, **kw):
    print("»", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def find_python(install_dir: Path, minor: str) -> Path:
    for exe in sorted(install_dir.glob(f"cpython-{minor}*-windows-x86_64-*/python.exe")):
        return exe.parent
    raise SystemExit(f"Python {minor} introuvable dans {install_dir}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "dist", help="dossier de sortie")
    ap.add_argument("--archive", action="store_true", help="créer aussi une archive 7z")
    ap.add_argument("--volume", default="1900m",
                    help="taille des volumes de l'archive (limite GitHub : 2 Go par fichier)")
    args = ap.parse_args()
    if sys.platform != "win32":
        raise SystemExit("la version portable se construit sous Windows")

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]
    minor = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    name = f"Fresque-{version}-windows-x64"
    out = args.out.resolve()
    dist = out / name
    work = out / "_build"
    if dist.exists():
        shutil.rmtree(dist)
    work.mkdir(parents=True, exist_ok=True)

    # 1. Python autonome (relocalisable), copié dans python\.
    pyinst = work / "python"
    run("uv", "python", "install", minor, "--install-dir", pyinst)
    shutil.copytree(find_python(pyinst, minor), dist / "python")
    python = dist / "python" / "python.exe"
    # Ce Python appartient au dossier portable : pip peut y installer des paquets.
    for marker in (dist / "python").rglob("EXTERNALLY-MANAGED"):
        marker.unlink()

    # 2. Dépendances verrouillées (uv.lock), puis Fresque lui-même.
    reqs = work / "requirements.txt"
    run("uv", "export", "--frozen", "--no-dev", "--no-hashes", "--no-emit-project",
        *[a for e in EXTRAS for a in ("--extra", e)], "-o", reqs, cwd=ROOT)
    env = {**os.environ, "UV_PYTHON_DOWNLOADS": "never"}
    run("uv", "pip", "install", "--python", python, "--compile-bytecode",
        "--index-strategy", "unsafe-best-match",
        "--extra-index-url", PORTABLE["torch-index"],
        "-r", reqs, env=env)
    run("uv", "pip", "install", "--python", python, "--no-deps", "--compile-bytecode",
        "--reinstall-package", "fresque", ROOT, env=env)

    # uv, pour les mises à jour depuis l'éditeur (dépendances qui changent).
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("uv introuvable")
    shutil.copy2(uv, dist / "uv.exe")

    # 3. Lanceur, documentation, exemples, dossiers vides.
    (dist / "Fresque.bat").write_text(LAUNCHER.replace("\n", "\r\n"), encoding="ascii")
    (dist / "LISEZ-MOI.txt").write_text(README_TXT.format(version=version), encoding="utf-8-sig")
    for doc in DOCS:
        shutil.copy2(ROOT / doc, dist / doc)
    shutil.copytree(ROOT / "docs", dist / "docs")
    shutil.copytree(ROOT / "workflows", dist / "workflows")
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        (dist / "models" / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("outputs", "inputs"):
        (dist / sub).mkdir(exist_ok=True)

    # 4. Vérification : la version portable démarre et voit le matériel.
    run(python, "-I", "-c", "import fresque, torch, diffusers, fastapi, cv2; "
        "print('fresque', fresque.__version__, '| torch', torch.__version__, "
        "'| CUDA', torch.cuda.is_available())")
    size = sum(f.stat().st_size for f in dist.rglob("*") if f.is_file())
    print(f"\nVersion portable : {dist} ({size / 2**30:.1f} Go)")

    if args.archive:
        seven = next((p for p in SEVEN_ZIP if Path(p).is_file()), shutil.which("7z"))
        if not seven:
            raise SystemExit("7-Zip introuvable : archive non créée")
        archive = out / f"{name}.7z"
        for old in out.glob(f"{name}.7z*"):
            old.unlink()
        run(seven, "a", "-t7z", "-mx=5", "-mmt=on", f"-v{args.volume}", archive, dist)
        parts = sorted(out.glob(f"{name}.7z.*"))
        if len(parts) == 1:  # un seul volume : archive ordinaire
            parts[0].rename(archive)
        for part in sorted(out.glob(f"{name}.7z*")):
            print(f"  {part.name} ({part.stat().st_size / 2**30:.2f} Go)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Mise à jour de Fresque depuis GitHub.

Deux installations sont prises en charge :

- **code source** (dépôt git cloné, lancé par `fresque.bat` ou `uv run`) : `git pull`
  sur la branche main ; les dépendances suivent toutes seules au lancement suivant
  (`uv run` synchronise l'environnement sur `uv.lock`) ;
- **version portable** (dossier `python\\` à côté du lanceur) : le code de la nouvelle
  version est téléchargé (archive GitHub, quelques Mo), les dépendances sont
  synchronisées sur son `uv.lock` par le `uv.exe` fourni avec la version portable
  (seuls les paquets qui ont changé sont téléchargés), puis Fresque est réinstallé.

L'installation se fait application arrêtée : Windows verrouille les bibliothèques
chargées (PyTorch). L'éditeur demande donc la mise à jour (`request`), l'application
s'arrête avec le code `RESTART_CODE`, et le lanceur exécute `fresque update --apply`
avant de relancer l'application.

Ce module n'utilise que la bibliothèque standard : pendant l'installation, aucune
bibliothèque compilée (.pyd) n'est chargée, donc toutes peuvent être remplacées.
Lancement par le lanceur : `python -m fresque.update --apply`.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from fresque import __version__

log = logging.getLogger("fresque.update")

REPO = "mathgen44/Fresque"
LATEST_URL = f"https://api.github.com/repos/{REPO}/releases/latest"
ARCHIVE_URL = f"https://github.com/{REPO}/archive/refs/tags/{{tag}}.zip"
RESTART_CODE = 3  # l'application s'arrête pour être mise à jour puis relancée
PENDING = "update-pending.json"
CHECK_EVERY_S = 6 * 3600
# Fichiers du dépôt recopiés dans la version portable (les exemples de workflows ne
# sont ajoutés que s'ils n'existent pas, pour ne pas écraser ceux de l'utilisateur).
PORTABLE_DOCS = ["README.md", "README.fr.md", "LICENSE", "config.example.yaml"]


class UpdateError(RuntimeError):
    pass


def parse_version(text: str) -> tuple[int, ...]:
    """« v0.2.0 » → (0, 2, 0). Les suffixes (rc, dev…) sont ignorés."""
    return tuple(int(n) for n in re.findall(r"\d+", text.split("-")[0].split("+")[0])[:3])


@dataclass
class Release:
    tag: str
    notes: str
    url: str
    published: str

    @property
    def version(self) -> str:
        return self.tag.lstrip("v")


def install_mode(root: Path) -> str | None:
    """« git », « portable », ou None (installation inconnue : mise à jour manuelle)."""
    root = Path(root)
    portable = root / "python"
    if (portable / "python.exe").is_file():
        try:
            Path(sys.executable).resolve().relative_to(portable.resolve())
            return "portable"
        except ValueError:
            pass
    if (root / ".git").exists() and shutil.which("git"):
        return "git"
    return None


class Updater:
    def __init__(self, root: Path | str = ".", *, current: str = __version__, fetch=None,
                 runner=None, check_every_s: float = CHECK_EVERY_S):
        """`root` : dossier de l'installation (celui du lanceur). `fetch(url, headers)` :
        lecture HTTP (tests). `runner(cmd, cwd)` : exécute une commande (tests)."""
        self.root = Path(root).resolve()
        self.current = current
        self.fetch = fetch or _fetch
        self.runner = runner or self._run
        self.check_every_s = check_every_s
        self._checked_at = 0.0
        self._last: dict | None = None

    # --- Vérification -----------------------------------------------------------------

    def latest(self) -> Release:
        try:
            data = json.loads(self.fetch(LATEST_URL, {"Accept": "application/vnd.github+json"}))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise UpdateError("aucune version publiée") from None
            raise
        return Release(data["tag_name"], data.get("body") or "", data.get("html_url", ""),
                       data.get("published_at") or "")

    def check(self, force: bool = False) -> dict:
        """État de la mise à jour, gardé `check_every_s` (GitHub limite les appels)."""
        now = time.monotonic()
        if not force and self._last is not None and now - self._checked_at < self.check_every_s:
            return self._last
        mode = install_mode(self.root)
        status = {"current": self.current, "mode": mode, "available": False}
        try:
            rel = self.latest()
        except Exception as exc:  # hors ligne, limite d'appels…
            status["error"] = f"vérification impossible : {exc}"
            log.info("mise à jour : %s", status["error"])
        else:
            status.update(latest=rel.version, tag=rel.tag, notes=rel.notes, url=rel.url,
                          published=rel.published,
                          available=parse_version(rel.tag) > parse_version(self.current))
        status["can_apply"] = mode is not None
        if mode is None:
            status["reason"] = ("installation non reconnue : télécharger la nouvelle version "
                                "sur GitHub")
        self._last, self._checked_at = status, now
        return status

    # --- Demande et installation --------------------------------------------------------

    @property
    def pending_file(self) -> Path:
        return self.root / PENDING

    def request(self, tag: str) -> None:
        """Note la mise à jour à faire au prochain arrêt (par le lanceur)."""
        if install_mode(self.root) is None:
            raise UpdateError("installation non reconnue : mise à jour manuelle")
        self.pending_file.write_text(json.dumps({"tag": tag, "from": self.current}),
                                     encoding="utf-8")

    def pending(self) -> dict | None:
        try:
            return json.loads(self.pending_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def apply(self, tag: str | None = None) -> str:
        """Installe la mise à jour demandée (ou la dernière version). Renvoie un résumé."""
        mode = install_mode(self.root)
        if mode is None:
            raise UpdateError("installation non reconnue : mise à jour manuelle")
        tag = tag or (self.pending() or {}).get("tag") or self.latest().tag
        try:
            if mode == "git":
                return self._apply_git()
            return self._apply_portable(tag)
        finally:
            self.pending_file.unlink(missing_ok=True)

    @staticmethod
    def _run(cmd: list, cwd: Path | None = None) -> str:
        log.info("» %s", " ".join(str(c) for c in cmd))
        done = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        if done.returncode != 0:
            raise UpdateError(f"{Path(str(cmd[0])).name} a échoué : "
                              f"{(done.stderr or done.stdout).strip()[-800:]}")
        return done.stdout

    def _apply_git(self) -> str:
        git = ["git", "-C", self.root]
        if self.runner(git + ["status", "--porcelain", "--untracked-files=no"]).strip():
            raise UpdateError("des fichiers du dépôt ont été modifiés localement : mise à jour "
                              "annulée (git stash, puis réessayer)")
        branch = self.runner(git + ["rev-parse", "--abbrev-ref", "HEAD"]).strip()
        if branch != "main":
            raise UpdateError(f"branche « {branch} » : la mise à jour suit la branche main")
        before = self.runner(git + ["rev-parse", "--short", "HEAD"]).strip()
        self.runner(git + ["pull", "--ff-only", "origin", "main"])
        after = self.runner(git + ["rev-parse", "--short", "HEAD"]).strip()
        return "déjà à jour" if before == after else f"code mis à jour ({before} → {after})"

    def _uv(self) -> str:
        bundled = self.root / "uv.exe"
        found = str(bundled) if bundled.is_file() else shutil.which("uv")
        if not found:
            raise UpdateError("uv introuvable (uv.exe manque dans le dossier)")
        return found

    def _apply_portable(self, tag: str) -> str:
        uv = self._uv()
        with tempfile.TemporaryDirectory(prefix="fresque-maj-") as tmp:
            tmp = Path(tmp)
            archive = tmp / "source.zip"
            log.info("téléchargement de %s", tag)
            archive.write_bytes(self.fetch(ARCHIVE_URL.format(tag=tag), {}))
            with zipfile.ZipFile(archive) as z:
                z.extractall(tmp / "src")
            src = next(p for p in (tmp / "src").iterdir() if (p / "pyproject.toml").is_file())
            cfg = tomllib.loads((src / "pyproject.toml").read_text(encoding="utf-8"))
            portable = cfg.get("tool", {}).get("fresque", {}).get("portable", {})
            extras = portable.get("extras", ["inference", "quant", "server", "mesh3d"])
            reqs = tmp / "requirements.txt"
            self.runner([uv, "export", "--frozen", "--no-dev", "--no-hashes",
                         "--no-emit-project", *[a for e in extras for a in ("--extra", e)],
                         "-o", reqs], src)
            python = sys.executable
            index = ["--index-strategy", "unsafe-best-match"]
            if portable.get("torch-index"):
                index += ["--extra-index-url", portable["torch-index"]]
            # Synchronisation exacte : paquets nouveaux ou changés installés, retirés
            # s'ils ne servent plus. Fresque est réinstallé juste après.
            self.runner([uv, "pip", "sync", "--python", python, "--compile-bytecode",
                         *index, reqs])
            self.runner([uv, "pip", "install", "--python", python, "--no-deps",
                         "--compile-bytecode", "--reinstall-package", "fresque", src])
            for name in PORTABLE_DOCS:
                if (src / name).is_file():
                    shutil.copy2(src / name, self.root / name)
            if (src / "docs").is_dir():
                shutil.copytree(src / "docs", self.root / "docs", dirs_exist_ok=True)
            added = 0
            for wf in (src / "workflows").glob("*.json"):
                target = self.root / "workflows" / wf.name
                if not target.exists():
                    target.parent.mkdir(exist_ok=True)
                    shutil.copy2(wf, target)
                    added += 1
        return f"Fresque {tag} installé" + (f" ({added} nouvel(s) exemple(s))" if added else "")


def _fetch(url: str, headers: dict[str, str]) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": f"Fresque/{__version__}",
                                               **headers})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main(argv: list[str] | None = None) -> int:
    """`python -m fresque.update [--apply] [--root DOSSIER]` : vérifier, ou installer."""
    import argparse

    ap = argparse.ArgumentParser(prog="fresque update", description="mise à jour depuis GitHub")
    ap.add_argument("--apply", action="store_true", help="installer la mise à jour")
    ap.add_argument("--if-pending", action="store_true",
                    help="avec --apply : seulement si l'éditeur l'a demandée")
    ap.add_argument("--root", default=".", help="dossier de l'installation")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    up = Updater(args.root)
    if args.apply:
        if args.if_pending and up.pending() is None:
            return 0
        print("Mise à jour de Fresque…", flush=True)
        try:
            print(up.apply(), flush=True)
        except Exception as exc:
            print(f"Mise à jour impossible : {exc}", flush=True)
            return 1
        return 0
    st = up.check(force=True)
    if "error" in st:
        print(st["error"])
        return 1
    if st["available"]:
        print(f"Nouvelle version {st['latest']} (installée : {st['current']}) : {st['url']}")
        print("Installer : fresque update --apply" if st["can_apply"] else st["reason"])
    else:
        print(f"Fresque {st['current']} est à jour (dernière version : {st['latest']}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

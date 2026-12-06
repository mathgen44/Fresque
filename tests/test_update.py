"""Mise à jour depuis GitHub : vérification, installation (git et portable), API."""

import io
import json
import subprocess
import sys
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from fresque import update
from fresque.coordinator import Coordinator, create_app
from fresque.update import UpdateError, Updater, parse_version


def release(tag="v0.3.0"):
    return json.dumps({"tag_name": tag, "body": "- nouveautés", "published_at": "2026-12-07",
                       "html_url": f"https://github.com/{update.REPO}/releases/tag/{tag}"})


def fetcher(tag="v0.3.0", archive=b"", calls=None):
    def fetch(url, headers):
        if calls is not None:
            calls.append(url)
        if url == update.LATEST_URL:
            return release(tag).encode()
        if url == update.ARCHIVE_URL.format(tag=tag):
            return archive
        raise AssertionError(url)
    return fetch


def test_versions():
    assert parse_version("v0.10.0") > parse_version("0.9.3")
    assert parse_version("v1.2.3-rc1") == (1, 2, 3)
    assert parse_version("0.2.0+local") == (0, 2, 0)


def test_verification_et_cache(tmp_path):
    calls = []
    up = Updater(tmp_path, current="0.2.0", fetch=fetcher(calls=calls))
    st = up.check()
    assert st["available"] and st["latest"] == "0.3.0" and st["notes"] == "- nouveautés"
    assert st["mode"] is None and not st["can_apply"]  # ni git ni portable
    up.check()
    assert len(calls) == 1  # gardé en cache
    assert not Updater(tmp_path, current="0.3.0", fetch=fetcher()).check()["available"]


def test_verification_hors_ligne(tmp_path):
    def offline(url, headers):
        raise OSError("réseau injoignable")
    st = Updater(tmp_path, current="0.2.0", fetch=offline).check()
    assert not st["available"] and "injoignable" in st["error"]


# --- Installation depuis le code source (git) ------------------------------------------


def git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def repos(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()
    git("init", "-q", "-b", "main", cwd=origin)
    git("config", "user.email", "t@example.com", cwd=origin)
    git("config", "user.name", "t", cwd=origin)
    (origin / "a.txt").write_text("1")
    git("add", ".", cwd=origin)
    git("commit", "-qm", "un", cwd=origin)
    git("clone", "-q", str(origin), "local", cwd=tmp_path)
    return origin, tmp_path / "local"


def test_mise_a_jour_git(repos):
    origin, local = repos
    (origin / "a.txt").write_text("2")
    git("commit", "-qam", "deux", cwd=origin)
    up = Updater(local, fetch=fetcher())
    assert update.install_mode(local) == "git"
    up.request("v0.3.0")
    assert up.pending()["tag"] == "v0.3.0"
    assert "mis à jour" in up.apply()
    assert (local / "a.txt").read_text() == "2"
    assert up.pending() is None
    assert up.apply() == "déjà à jour"


def test_git_modifie_localement_ou_autre_branche(repos):
    _, local = repos
    (local / "a.txt").write_text("à moi")
    with pytest.raises(UpdateError, match="modifiés localement"):
        Updater(local, fetch=fetcher()).apply()
    git("checkout", "-q", "--", "a.txt", cwd=local)
    git("checkout", "-qb", "essai", cwd=local)
    with pytest.raises(UpdateError, match="branche"):
        Updater(local, fetch=fetcher()).apply()


# --- Version portable ---------------------------------------------------------------------


def source_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        root = "Fresque-0.3.0/"
        z.writestr(root + "pyproject.toml", '[project]\nname = "fresque"\n\n'
                   '[tool.fresque.portable]\nextras = ["cu140", "server"]\n'
                   'torch-index = "https://download.pytorch.org/whl/cu140"\n')
        z.writestr(root + "README.md", "nouveau README")
        z.writestr(root + "docs/images/a.png", b"png")
        z.writestr(root + "workflows/Nouveau.json", "{}")
        z.writestr(root + "workflows/Exemple simple.json", '{"nouveau": 1}')
    return buf.getvalue()


def test_mise_a_jour_portable(tmp_path, monkeypatch):
    (tmp_path / "python").mkdir()
    (tmp_path / "python" / "python.exe").write_bytes(b"")
    (tmp_path / "uv.exe").write_bytes(b"")
    (tmp_path / "workflows").mkdir()
    (tmp_path / "workflows" / "Exemple simple.json").write_text('{"le mien": 1}')
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python" / "python.exe"))
    commands = []

    def runner(cmd, cwd=None):
        commands.append([str(c) for c in cmd])
        if "export" in cmd:  # uv export écrit le fichier demandé
            out = cmd[cmd.index("-o") + 1]
            out.write_text("torch==9.9\n")
        return ""

    up = Updater(tmp_path, fetch=fetcher(archive=source_zip()), runner=runner)
    assert update.install_mode(tmp_path) == "portable"
    up.request("v0.3.0")
    assert up.apply() == "Fresque v0.3.0 installé (1 nouvel(s) exemple(s))"
    export, sync, install = commands
    assert export[0].endswith("uv.exe") and export[1] == "export"
    assert export[export.index("--extra") + 1] == "cu140"  # extras de la NOUVELLE version
    assert sync[1:3] == ["pip", "sync"] and "https://download.pytorch.org/whl/cu140" in sync
    assert install[1:3] == ["pip", "install"] and "--no-deps" in install
    assert (tmp_path / "README.md").read_text() == "nouveau README"
    assert (tmp_path / "docs" / "images" / "a.png").is_file()
    assert (tmp_path / "workflows" / "Nouveau.json").is_file()
    assert json.loads((tmp_path / "workflows" / "Exemple simple.json").read_text()) == \
        {"le mien": 1}  # non écrasé
    assert up.pending() is None


def test_installation_non_reconnue(tmp_path):
    with pytest.raises(UpdateError, match="non reconnue"):
        Updater(tmp_path, fetch=fetcher()).request("v0.3.0")


# --- API -------------------------------------------------------------------------------------


def test_api_mise_a_jour(repos, monkeypatch):
    _, local = repos
    exits = []
    monkeypatch.setattr("os._exit", exits.append)
    up = Updater(local, current="0.2.0", fetch=fetcher())
    app = create_app(Coordinator(), workflows_dir=local / "wf", update_root=up)
    with TestClient(app) as client:
        monkeypatch.delenv("FRESQUE_LAUNCHER", raising=False)
        st = client.get("/v1/update").json()
        assert st["available"] and st["mode"] == "git" and st["launcher"] is False
        r = client.post("/v1/update")
        assert r.status_code == 409 and "Fresque.bat" in r.json()["detail"]
        monkeypatch.setenv("FRESQUE_LAUNCHER", "1")
        r = client.post("/v1/update")
        assert r.status_code == 202 and r.json() == {"tag": "v0.3.0", "restarting": True}
        assert up.pending()["tag"] == "v0.3.0"
        for _ in range(40):
            if exits:
                break
            time.sleep(0.05)
        assert exits == [update.RESTART_CODE]


def test_api_verification_desactivee(tmp_path):
    with TestClient(create_app(Coordinator(), workflows_dir=tmp_path)) as client:
        assert client.get("/v1/update").json()["disabled"] is True
        assert client.post("/v1/update").status_code == 409

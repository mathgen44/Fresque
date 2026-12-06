"""Galerie : paramètres lus dans les PNG, recherche, pages."""

import json
import os

from fastapi.testclient import TestClient
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from fresque.coordinator import Coordinator, create_app


def save(path, params=None, mtime=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = PngInfo()
    if params is not None:
        meta.add_text("fresque", json.dumps(params, ensure_ascii=False))
    Image.new("RGB", (8, 8)).save(path, pnginfo=meta)
    if mtime:
        os.utime(path, (mtime, mtime))


def test_galerie_parametres_recherche_et_pages(tmp_path):
    out = tmp_path / "out"
    save(out / "a" / "phare.png", {"prompt": "un phare sous l'orage", "seed": 3}, 1000)
    save(out / "a" / "renard.png", {"prompt": "un Renard roux", "seed": 7}, 2000)
    save(out / "vieille.png", None, 500)  # image sans paramètres
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf", outputs_dir=out)
    with TestClient(app) as client:
        r = client.get("/v1/outputs")
        assert r.headers["X-Total-Count"] == "3"
        items = r.json()
        assert [i["path"] for i in items] == ["a/renard.png", "a/phare.png", "vieille.png"]
        assert items[0]["params"]["seed"] == 7 and items[2]["params"] is None

        found = client.get("/v1/outputs", params={"q": "renard ROUX"}).json()
        assert [i["path"] for i in found] == ["a/renard.png"]
        assert client.get("/v1/outputs", params={"q": "orage"}).json()[0]["path"] == "a/phare.png"

        page = client.get("/v1/outputs", params={"limit": 1, "offset": 1})
        assert [i["path"] for i in page.json()] == ["a/phare.png"]
        assert page.headers["X-Total-Count"] == "3"


def test_galerie_sans_dossier(tmp_path):
    with TestClient(create_app(Coordinator(), workflows_dir=tmp_path)) as client:
        r = client.get("/v1/outputs")
        assert r.json() == [] and r.headers["X-Total-Count"] == "0"

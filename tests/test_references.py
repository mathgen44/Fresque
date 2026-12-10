"""Images de référence : envoi, nœud « Charger une image », transmission au moteur."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_distributed import FakeEngine
from test_workflow import basic

from fresque import nodes
from fresque.coordinator import Coordinator, create_app
from fresque.protocol import StepKind, WorkerRegistration
from fresque.uploads import UploadError, UploadStore
from fresque.worker import Worker


def png(w=64, h=48, color=(200, 30, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def test_envoi_verifie_et_sans_doublon(tmp_path):
    store = UploadStore(tmp_path)
    a = store.save(png(), "Mon chat.png")
    assert a["id"].startswith("Mon-chat_") and a["id"].endswith(".png")
    assert (a["width"], a["height"]) == (64, 48)
    assert store.save(png(), "autre nom.png")["id"].split("_")[-1] == a["id"].split("_")[-1]
    assert store.size(a["id"]) == (64, 48)
    with pytest.raises(UploadError):
        store.save(b"pas une image", "x.png")
    with pytest.raises(UploadError):
        store.path("../secret.png")


def with_reference(image_id, taille=True):
    wf = basic()
    wf["nodes"]["9"] = {"type": "LoadImage", "widgets": {"image": image_id}}
    wf["nodes"]["3"]["inputs"]["reference_1"] = {"node": "9", "output": "image"}
    wf["nodes"]["3"]["widgets"]["taille_reference"] = taille
    return wf


def test_reference_transmise_et_taille_calee_sur_elle(tmp_path):
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf", inputs_dir=tmp_path / "in")
    with TestClient(app) as client:
        up = client.post("/v1/uploads?name=chat.png", content=png(1600, 1200)).json()
        run = client.post("/v1/runs", json=with_reference(up["id"])).json()
        job = client.get(f"/v1/jobs/{run['jobs'][0]}").json()
        assert job["request"]["images"] == [up["id"]]
        # 1600×1200 ramené à 1 Mpx et à un multiple de 16, comme le fait le pipeline.
        assert (job["request"]["width"], job["request"]["height"]) == (1168, 880)
        client.post(f"/v1/runs/{run['id']}/cancel")  # sinon le second attend son tour
        run2 = client.post("/v1/runs", json=with_reference(up["id"], taille=False)).json()
        job2 = client.get(f"/v1/jobs/{run2['jobs'][0]}").json()
        assert (job2["request"]["width"], job2["request"]["height"]) == (512, 768)
        options = next(n for n in client.get("/v1/nodes").json()["nodes"]
                       if n["type"] == "LoadImage")["widgets"][0]["options"]
        assert up["id"] in options


def test_image_absente_ou_non_choisie_signalee(tmp_path):
    with TestClient(create_app(Coordinator(), workflows_dir=tmp_path,
                               inputs_dir=tmp_path / "in")) as client:
        cases = (("", "aucune image"), ("absente_0123456789ab.png", "introuvable"))
        for image_id, fragment in cases:
            r = client.post("/v1/runs", json=with_reference(image_id))
            assert r.status_code == 422 and r.json()["node"] == "9"
            assert fragment in r.json()["detail"]


def test_image_produite_reutilisee_comme_reference(tmp_path):
    out = tmp_path / "out"
    (out / "2026-12-06").mkdir(parents=True)
    (out / "2026-12-06" / "phare.png").write_bytes(png())
    app = create_app(Coordinator(), workflows_dir=tmp_path, outputs_dir=out,
                     inputs_dir=tmp_path / "in")
    with TestClient(app) as client:
        r = client.post("/v1/uploads/from-output?path=2026-12-06/phare.png")
        assert r.status_code == 201 and r.json()["id"].startswith("phare_")
        assert client.post("/v1/uploads/from-output?path=../../etc/passwd").status_code == 404


class RefEngine(FakeEngine):
    def denoise(self, embeds, *, images=None, **kw):
        self.images = images
        return super().denoise(embeds, **kw)


def test_le_worker_transmet_les_references_au_moteur(tmp_path):
    app = create_app(Coordinator(), workflows_dir=tmp_path, inputs_dir=tmp_path / "in")
    with TestClient(app) as client:
        up = client.post("/v1/uploads?name=ref.png", content=png(32, 32, (10, 200, 10))).json()
        engine = RefEngine()
        reg = WorkerRegistration(name="pc", roles=list(StepKind), model=nodes.DEFAULT_MODEL)
        w = Worker("", reg, engine, lease_wait_s=0.2, client=client)
        w.base = ""
        w.register()
        client.post("/v1/runs", json=with_reference(up["id"], taille=False))
        for _ in range(3):
            w.run_once()
        assert len(engine.images) == 1 and engine.images[0].getpixel((0, 0)) == (10, 200, 10)

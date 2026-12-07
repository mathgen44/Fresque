"""Identité du visage : SFace en PyTorch, alignement dérivable, nœud et worker."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from test_distributed import MODEL
from test_references import png
from test_workflow import RefEngine, basic

from fresque import identity, onnx_torch
from fresque.coordinator import Coordinator, create_app
from fresque.protocol import StepKind, WorkerRegistration
from fresque.worker import Worker

SFACE = Path("models/faces/face_recognition_sface_2021dec.onnx")


@pytest.mark.skipif(not SFACE.is_file(), reason="modèle SFace absent")
def test_sface_pytorch_identique_a_opencv():
    net = onnx_torch.load(SFACE)
    rec = cv2.FaceRecognizerSF.create(str(SFACE), "")
    rgb = cv2.GaussianBlur(np.random.default_rng(1).integers(0, 255, (112, 112, 3),
                                                             dtype=np.uint8), (0, 0), 2)
    ref = rec.feature(rgb[..., ::-1].copy()).ravel()  # OpenCV : BGR
    out = net(torch.from_numpy(rgb).permute(2, 0, 1)[None].float()).detach().numpy().ravel()
    assert np.abs(ref - out).max() < 1e-3


def test_alignement_derivable_identique_a_opencv():
    rng = np.random.default_rng(0)
    zone = cv2.GaussianBlur(rng.integers(0, 255, (160, 192, 3), dtype=np.uint8), (0, 0), 3)
    pts = np.float32([(70, 60), (120, 62), (95, 90), (75, 115), (118, 116)])
    m, _ = cv2.estimateAffinePartial2D(pts, np.float32(identity.TEMPLATE))
    expected = cv2.warpAffine(zone, m, (112, 112)).astype(np.float32)
    pix = torch.from_numpy(zone).permute(2, 0, 1)[None].float()
    grid = torch.nn.functional.affine_grid(identity._affine_grid_theta(m, 192, 160),
                                           (1, 3, 112, 112), align_corners=False)
    got = torch.nn.functional.grid_sample(pix, grid, align_corners=False)[0]
    got = got.permute(1, 2, 0).numpy()
    assert np.abs(got[8:-8, 8:-8] - expected[8:-8, 8:-8]).mean() < 2.0


def _identity_workflow(ref, refs=0):
    wf = basic()
    wf["nodes"]["8"] = {"type": "LoadImage", "widgets": {"image": ref}}
    wf["nodes"]["9"] = {"type": "FaceIdentity", "widgets": {"force": 0.0},
                        "inputs": {"conditionnement": {"node": "2",
                                                       "output": "conditionnement"},
                                   "visage": {"node": "8", "output": "image"}}}
    wf["nodes"]["3"]["inputs"]["conditionnement"] = {"node": "9", "output": "conditionnement"}
    for i in range(1, refs + 1):
        wf["nodes"]["3"]["inputs"][f"reference_{i}"] = {"node": "8", "output": "image"}
    return wf


class FakeFaces:
    def boxes(self, image):
        w, h = image.size
        return [(w / 4, h / 4, w / 2, h / 2)]


def test_noeud_identite_gros_plan_ajoute(tmp_path):
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf", inputs_dir=tmp_path / "in")
    with TestClient(app) as client:
        ref = client.post("/v1/uploads?name=moi.png", content=png(300, 400)).json()["id"]
        engine = RefEngine()
        reg = WorkerRegistration(name="pc", model=MODEL, roles=[
            StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE])
        w = Worker("", reg, engine, lease_wait_s=0.2, client=client,
                   analyzer_factory=FakeFaces)
        w.base = ""
        w.register()
        run = client.post("/v1/runs", json=_identity_workflow(ref, refs=1))
        assert run.status_code == 201, run.text
        job = client.get(f"/v1/jobs/{run.json()['jobs'][0]}").json()
        assert job["request"]["identity"] == {"reference": ref, "strength": 0.0,
                                              "close_up": True}
        assert job["request"]["prompt"].endswith(
            "Image 2 is a close-up of the same person's face: reproduce this face exactly.")
        while w.run_once():
            pass
        # Référence, puis le gros plan carré du visage.
        assert engine.refs == [[(300, 400), (identity.CLOSE_UP_SIZE,) * 2]]


def test_gros_plan_compte_dans_les_references(tmp_path):
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf", inputs_dir=tmp_path / "in")
    with TestClient(app) as client:
        ref = client.post("/v1/uploads?name=moi.png", content=png()).json()["id"]
        r = client.post("/v1/runs", json=_identity_workflow(ref, refs=4))
        assert r.status_code == 422
        assert "gros plan" in r.json()["detail"]


def test_lot_detoure_en_reference_et_en_visage(tmp_path):
    """Lot de 2 photos → détourage → référence du débruitage et visage de référence :
    chaque photo détourée remplit les deux, une génération par photo."""
    from test_background import FakeRemover

    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf", inputs_dir=tmp_path / "in",
                     outputs_dir=tmp_path / "out")
    with TestClient(app) as client:
        a = client.post("/v1/uploads?name=a.png", content=png(8, 8)).json()["id"]
        b = client.post("/v1/uploads?name=b.png", content=png(8, 8)).json()["id"]
        engine = RefEngine()
        order = []
        remover = FakeRemover()
        remove, denoise = remover.remove, engine.denoise
        remover.remove = lambda data: order.append("détourage") or remove(data)
        engine.denoise = lambda *a, **k: order.append("génération") or denoise(*a, **k)
        reg = WorkerRegistration(name="pc", model=MODEL, roles=[
            StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE, StepKind.MATTE])
        w = Worker("", reg, engine, lease_wait_s=0.2, client=client,
                   analyzer_factory=FakeFaces, remover_factory=lambda: remover)
        w.base = ""
        w.register()
        wf = _identity_workflow(a, refs=1)
        wf["nodes"]["8"] = {"type": "ImageBatch", "widgets": {"images": [a, b]}}
        wf["nodes"]["10"] = {"type": "RemoveBackground",
                             "inputs": {"image": {"node": "8", "output": "image"}}}
        wf["nodes"]["3"]["inputs"]["reference_1"] = {"node": "10", "output": "image"}
        wf["nodes"]["9"]["inputs"]["visage"] = {"node": "10", "output": "image"}
        run = client.post("/v1/runs", json=wf)
        assert run.status_code == 201, run.text
        while w.run_once():
            pass
        view = client.get(f"/v1/runs/{run.json()['id']}").json()
        assert view["state"] == "done", view
        jobs = [client.get(f"/v1/jobs/{j}").json() for j in view["jobs"]]
        # Image après image, de bout en bout : détourage de a, sa génération, puis b.
        assert order == ["détourage", "génération"] * 2
        gens = [j["request"] for j in jobs if not j["request"]["source_image"]]
        for r in gens:  # la photo détourée aux deux endroits
            assert r["images"][0] == r["identity"]["reference"] not in (a, b, "")
        assert len(engine.refs) == 2
        # Détourages : non enregistrés, affichés sur leur nœud, supprimés à la fin.
        assert [j["file"] for j in jobs if j["request"]["source_image"]] == [None, None]
        assert len(list((tmp_path / "out").rglob("*.png"))) == 2
        assert len(view["nodes"]["10"]["images"]) == 2
        assert view["nodes"]["8"]["done"] == 2
        assert not any((tmp_path / "in" / ".tmp").iterdir())
        assert {u["id"] for u in client.get("/v1/uploads").json()} == {a, b}

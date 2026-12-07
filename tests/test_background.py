"""Suppression de l'arrière-plan : étape « matte », nœud, images chargées — sans modèle."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
from test_distributed import MODEL, FakeEngine
from test_references import png
from test_workflow import basic

from fresque import nodes
from fresque.background import alpha_to_rgba
from fresque.coordinator import Coordinator, create_app
from fresque.protocol import GenerateRequest, StepKind, WorkerRegistration, job_steps
from fresque.worker import Worker

ROLES = [StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE, StepKind.MATTE,
         StepKind.ANALYZE]


class FakeRemover:
    """Rend l'image en RGBA, moitié gauche transparente."""

    def __init__(self):
        self.calls = 0

    def remove(self, data: bytes) -> bytes:
        self.calls += 1
        image = Image.open(io.BytesIO(data)).convert("RGB")
        alpha = np.zeros((8, 8), np.float32)
        alpha[:, 4:] = 1.0
        buf = io.BytesIO()
        alpha_to_rgba(image, alpha).save(buf, format="PNG")
        return buf.getvalue()


def _setup(tmp_path):
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf", inputs_dir=tmp_path / "in",
                     outputs_dir=tmp_path / "out")
    return app


def _worker(client, remover):
    reg = WorkerRegistration(name="pc", roles=ROLES, model=MODEL)
    w = Worker("", reg, FakeEngine(), lease_wait_s=0.2, client=client,
               remover_factory=lambda: remover)
    w.base = ""
    w.register()
    return w


def test_etapes_du_job():
    assert job_steps(GenerateRequest(prompt="p", remove_background=True)) == (
        StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE, StepKind.MATTE)
    assert job_steps(GenerateRequest(source_image="x.png", analyze_faces=True)) == (
        StepKind.MATTE, StepKind.ANALYZE)
    with pytest.raises(ValidationError, match="prompt est vide"):
        GenerateRequest(prompt="")


def test_alpha_redimensionne_a_la_taille_de_l_image():
    alpha = np.ones((16, 16), np.float32)
    alpha[:, :8] = 0.0
    out = alpha_to_rgba(Image.new("RGB", (64, 32), (10, 20, 30)), alpha)
    assert out.mode == "RGBA" and out.size == (64, 32)
    assert out.getpixel((2, 16))[3] == 0 and out.getpixel((60, 16)) == (10, 20, 30, 255)


def _with_background_removal(wf):
    wf["nodes"]["6"] = {"type": "RemoveBackground",
                        "inputs": {"image": {"node": "4", "output": "image"}}}
    wf["nodes"]["5"]["inputs"]["image"] = {"node": "6", "output": "image"}
    return wf


def test_image_produite_detouree_et_enregistree(tmp_path):
    with TestClient(_setup(tmp_path)) as client:
        remover = FakeRemover()
        w = _worker(client, remover)
        run = client.post("/v1/runs", json=_with_background_removal(basic())).json()
        while w.run_once():
            pass
        view = client.get(f"/v1/runs/{run['id']}").json()
        assert view["state"] == "done", view
        assert view["nodes"]["6"]["done"] == 1 and remover.calls == 1
        image = Image.open(io.BytesIO(client.get(view["nodes"]["5"]["images"][0]).content))
        assert image.mode == "RGBA" and image.getpixel((0, 0))[3] == 0
        saved = Image.open(tmp_path / "out" / view["nodes"]["5"]["files"][0])
        assert saved.mode == "RGBA"


def test_images_chargees_detourees_sans_generation(tmp_path):
    with TestClient(_setup(tmp_path)) as client:
        ids = [client.post(f"/v1/uploads?name=p{i}.png", content=png(8, 8, (i, 0, 0))
                           ).json()["id"] for i in range(2)]
        remover = FakeRemover()
        w = _worker(client, remover)
        wf = {"nodes": {
            "1": {"type": "ImageBatch", "widgets": {"images": ids}},
            "2": {"type": "RemoveBackground", "inputs": {"image": {"node": "1",
                                                                    "output": "image"}}},
            "3": {"type": "SaveImage", "widgets": {"prefixe": "detoure"},
                  "inputs": {"image": {"node": "2", "output": "image"}}},
        }}
        run = client.post("/v1/runs", json=wf)
        assert run.status_code == 201, run.text
        run = run.json()
        assert len(run["jobs"]) == 2
        while w.run_once():
            pass
        view = client.get(f"/v1/runs/{run['id']}").json()
        assert view["state"] == "done" and view["nodes"]["3"]["done"] == 2
        assert view["nodes"]["1"]["done"] == 2  # avancement du lot
        assert w.engine.calls == []  # aucune génération
        jobs = [client.get(f"/v1/jobs/{j}").json() for j in run["jobs"]]
        assert [j["request"]["source_image"] for j in jobs] == ids


def test_image_detouree_en_reference_sur_fond_blanc(tmp_path):
    with TestClient(_setup(tmp_path)) as client:
        reg = WorkerRegistration(name="pc", roles=ROLES, model=MODEL)
        w = Worker("", reg, FakeEngine(), lease_wait_s=0.2, client=client)
        w.base = ""
        buf = io.BytesIO()
        Image.new("RGBA", (4, 4), (255, 0, 0, 0)).save(buf, format="PNG")
        image_id = client.post("/v1/uploads?name=t.png", content=buf.getvalue()).json()["id"]
        assert w._reference(image_id).getpixel((0, 0)) == (255, 255, 255)


def test_schema_du_noeud():
    spec = next(n for n in nodes.schema()["nodes"] if n["type"] == "RemoveBackground")
    assert spec["inputs"][0]["type"] == "IMAGE,REFERENCE" and spec["step"] == "matte"

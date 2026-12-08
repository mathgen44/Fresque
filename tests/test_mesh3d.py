"""Image vers 3D : étape « mesh3d », nœuds, GLB enregistré et servi — sans TRELLIS.2."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from test_background import FakeRemover, _setup
from test_distributed import MODEL, FakeEngine
from test_references import png
from test_workflow import basic

from fresque import nodes
from fresque.protocol import GenerateRequest, StepKind, WorkerRegistration, job_steps
from fresque.worker import Worker

ROLES = [StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE, StepKind.MATTE,
         StepKind.MESH3D]
GLB = b"glTF-factice"


class FakePipe:
    """TRELLIS.2 factice : note l'image reçue (détourée) et ses réglages."""

    device = "cpu"
    mask_fn = None

    def __init__(self):
        self.calls = []

    def run(self, image, seed, resolution, progress=None, views=()):
        self.calls.append((image.mode, seed, resolution))
        self.views = [v.size for v in views]
        for label in ("structure", "forme", "texture"):
            progress(label)
        return "résultat"


@pytest.fixture
def fake_export(monkeypatch):
    calls = []

    def to_glb(result, path, *, target_faces, texture_size, device, progress=None,
               normal_map=True, occlusion=True, max_hole=None):
        assert normal_map == occlusion
        calls.append((result, target_faces, texture_size, normal_map, max_hole))
        path.write_bytes(GLB)
        return {}

    import fresque.trellis2.export as export

    monkeypatch.setattr(export, "to_glb", to_glb)
    return calls


def _worker(client, pipe):
    reg = WorkerRegistration(name="pc", roles=ROLES, model=MODEL)
    w = Worker("", reg, FakeEngine(), lease_wait_s=0.2, client=client,
               remover_factory=FakeRemover, mesh3d_factory=lambda: pipe)
    w.base = ""
    w.register()
    return w


def _with_3d(wf, **widgets):
    wf["nodes"]["6"] = {"type": "ImageTo3D", "widgets": widgets,
                        "inputs": {"image": {"node": "4", "output": "image"}}}
    wf["nodes"]["7"] = {"type": "SaveModel3D", "widgets": {"prefixe": "objet"},
                        "inputs": {"modele3d": {"node": "6", "output": "modele3d"}}}
    return wf


def test_etapes_du_job():
    spec = {"seed": 1}
    assert job_steps(GenerateRequest(prompt="p", mesh3d=spec)) == (
        StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE, StepKind.MATTE, StepKind.MESH3D)
    assert job_steps(GenerateRequest(prompt="p", remove_background=True, mesh3d=spec)) == (
        StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE, StepKind.MATTE, StepKind.MESH3D)
    assert job_steps(GenerateRequest(source_image="x.png", mesh3d=spec)) == (
        StepKind.MATTE, StepKind.MESH3D)
    with pytest.raises(ValidationError, match="1024 ou 1536"):
        GenerateRequest(prompt="p", mesh3d={"resolution": 512})
    with pytest.raises(ValidationError, match="ne vont pas ensemble"):
        GenerateRequest(prompt="p", mesh3d=spec, analyze_faces=True)


def test_image_generee_puis_modele_3d(tmp_path, fake_export):
    with TestClient(_setup(tmp_path)) as client:
        pipe = FakePipe()
        w = _worker(client, pipe)
        wf = _with_3d(basic(), graine=7, resolution="1536", faces=50_000, texture="1024",
                      relief=False, trous=False)
        del wf["nodes"]["5"]  # sans « Enregistrer l'image »
        run = client.post("/v1/runs", json=wf)
        assert run.status_code == 201, run.text
        run = run.json()
        while w.run_once():
            pass
        view = client.get(f"/v1/runs/{run['id']}").json()
        assert view["state"] == "done", view
        assert pipe.calls == [("RGBA", 7, 1536)]  # image détourée avant la 3D
        assert fake_export == [("résultat", 50_000, 1024, False, 0.0)]
        st = view["nodes"]["7"]
        assert view["nodes"]["6"]["done"] == 1
        assert len(st["models"]) == 1 and len(st["images"]) == 1
        assert client.get(st["models"][0]).content == GLB
        # Seul le GLB est enregistré (l'image détourée sert de vignette).
        assert len(st["files"]) == 1 and st["files"][0].endswith(".glb")
        assert "objet_" in st["files"][0] and "_g7_" in st["files"][0]  # graine de la 3D
        assert (tmp_path / "out" / st["files"][0]).read_bytes() == GLB
        job = client.get(f"/v1/jobs/{run['jobs'][0]}").json()
        assert job["model_url"] == st["models"][0] and job["model_file"] == st["files"][0]


def test_image_enregistree_et_modele_3d_sans_double_generation(tmp_path, fake_export):
    with TestClient(_setup(tmp_path)) as client:
        w = _worker(client, FakePipe())
        run = client.post("/v1/runs", json=_with_3d(basic())).json()
        assert len(run["jobs"]) == 1  # l'image n'est générée qu'une fois
        while w.run_once():
            pass
        view = client.get(f"/v1/runs/{run['id']}").json()
        assert view["state"] == "done", view
        assert len(w.engine.calls) == 3  # encode, denoise, decode
        image_files = view["nodes"]["5"]["files"]
        assert len(image_files) == 1 and image_files[0].endswith(".png")
        assert view["nodes"]["7"]["files"][0].endswith(".glb")


def test_image_chargee_vers_3d(tmp_path, fake_export):
    with TestClient(_setup(tmp_path)) as client:
        image_id = client.post("/v1/uploads?name=objet.png", content=png(8, 8, (9, 9, 9))
                               ).json()["id"]
        pipe = FakePipe()
        w = _worker(client, pipe)
        wf = {"nodes": {
            "1": {"type": "LoadImage", "widgets": {"image": image_id}},
            "2": {"type": "ImageTo3D", "inputs": {"image": {"node": "1", "output": "image"}}},
            "3": {"type": "SaveModel3D",
                  "inputs": {"modele3d": {"node": "2", "output": "modele3d"}}},
        }}
        run = client.post("/v1/runs", json=wf)
        assert run.status_code == 201, run.text
        while w.run_once():
            pass
        view = client.get(f"/v1/runs/{run.json()['id']}").json()
        assert view["state"] == "done", view
        assert w.engine.calls == [] and pipe.calls == [("RGBA", 42, 1024)]
        assert client.get(view["nodes"]["3"]["models"][0]).content == GLB


def test_modele_3d_absent_pour_une_image():
    with pytest.raises(ValueError, match="analyse des visages"):
        nodes.image_to_3d("6", nodes.Image(None, "4", faces=nodes.FaceCheck("5")),
                          42, "1024", 200_000, "2048")
    spec = next(n for n in nodes.schema()["nodes"] if n["type"] == "SaveModel3D")
    assert spec["terminal"] and spec["inputs"][0]["type"] == "MESH"


def test_trellis_libere_apres_inactivite(tmp_path, fake_export, monkeypatch):
    import fresque.worker as worker_module

    with TestClient(_setup(tmp_path)) as client:
        made = []
        reg = WorkerRegistration(name="pc", roles=ROLES, model=MODEL)
        w = Worker("", reg, FakeEngine(), lease_wait_s=0.2, client=client,
                   remover_factory=FakeRemover,
                   mesh3d_factory=lambda: made.append(FakePipe()) or made[-1])
        w.base = ""
        w.register()
        client.post("/v1/runs", json=_with_3d(basic()))
        while w.run_once():
            pass
        assert len(made) == 1 and w._trellis is made[0]
        w._drop_idle_trellis()  # dernière tâche toute récente : gardé
        assert w._trellis is made[0]
        monkeypatch.setattr(worker_module, "MESH3D_KEEP_S", 0)
        w._drop_idle_trellis()
        assert w._trellis is None


def test_vues_supplementaires(tmp_path, fake_export):
    with TestClient(_setup(tmp_path)) as client:
        ids = [client.post(f"/v1/uploads?name=v{i}.png", content=png(8 + i, 8, (9, 9, 9))
                           ).json()["id"] for i in range(3)]
        pipe = FakePipe()
        w = _worker(client, pipe)
        wf = {"nodes": {
            "1": {"type": "LoadImage", "widgets": {"image": ids[0]}},
            "2": {"type": "LoadImage", "widgets": {"image": ids[1]}},
            "3": {"type": "LoadImage", "widgets": {"image": ids[2]}},
            "4": {"type": "ImageTo3D", "inputs": {
                "image": {"node": "1", "output": "image"},
                "vue2": {"node": "2", "output": "image"},
                "vue4": {"node": "3", "output": "image"}}},
            "5": {"type": "SaveModel3D",
                  "inputs": {"modele3d": {"node": "4", "output": "modele3d"}}},
        }}
        run = client.post("/v1/runs", json=wf)
        assert run.status_code == 201, run.text
        while w.run_once():
            pass
        view = client.get(f"/v1/runs/{run.json()['id']}").json()
        assert view["state"] == "done", view
        assert pipe.views == [(9, 8), (10, 8)]  # dans l'ordre, sans l'image principale


def test_vue_produite_refusee(tmp_path):
    wf = _with_3d(basic())
    wf["nodes"]["6"]["inputs"]["vue2"] = {"node": "4", "output": "image"}
    with TestClient(_setup(tmp_path)) as client:
        run = client.post("/v1/runs", json=wf)
        assert run.status_code == 422 and "Charger une image" in run.json()["detail"], run.text


def test_moyenne_des_vues():
    torch = pytest.importorskip("torch")
    from fresque.trellis2.pipeline import AveragedViews

    def model(x, t, cond, scale=1.0):
        return x * cond * scale

    avg = AveragedViews(model)
    x = torch.ones(2)
    assert torch.equal(avg(x, 0, torch.tensor(3.0)), torch.full((2,), 3.0))  # une vue
    out = avg(x, 0, [torch.tensor(1.0), torch.tensor(2.0), torch.tensor(6.0)], scale=2.0)
    assert torch.allclose(out, torch.full((2,), 6.0))

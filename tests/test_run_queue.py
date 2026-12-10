"""File des lancements de l'éditeur : chacun figé à sa soumission, exécutés l'un
après l'autre, annulables tant qu'ils attendent — sans GPU."""

from fastapi.testclient import TestClient
from test_distributed import FakeEngine
from test_workflow import basic

from fresque import nodes
from fresque.coordinator import Coordinator, create_app
from fresque.protocol import StepKind, WorkerRegistration
from fresque.worker import Worker
from fresque.workflow import Workflow, compile_workflow


def setup(tmp_path):
    coord = Coordinator()
    client = TestClient(create_app(coord, workflows_dir=tmp_path))
    return coord, client


def worker_for(client):
    reg = WorkerRegistration(name="pc", roles=list(StepKind), model=nodes.DEFAULT_MODEL)
    worker = Worker("", reg, FakeEngine(), lease_wait_s=0.2, client=client)
    worker.base = ""
    worker.register()
    return worker


def submit(client, **kw):
    wf = basic(**{k: v for k, v in kw.items() if k != "label"})
    wf["label"] = kw.get("label", "")
    r = client.post("/v1/runs", json=wf)
    assert r.status_code == 201, r.text
    return r.json()


def test_lancements_successifs_executes_l_un_apres_l_autre(tmp_path):
    coord, client = setup(tmp_path)
    with client:
        worker = worker_for(client)
        first = submit(client, seed=3, images=2, label="phare")
        second = submit(client, prompt="un moulin", seed=10, label="moulin")
        assert first["position"] is None and len(first["jobs"]) == 2
        # Le second attend : aucun job envoyé, mais ses images sont annoncées.
        assert second["state"] == "queued" and second["position"] == 0
        assert second["jobs"] == [] and second["total"] == 1
        queue = client.get("/v1/runs").json()
        assert [r["id"] for r in queue["running"]] == [first["id"]]
        assert [(r["id"], r["label"]) for r in queue["queued"]] == [(second["id"], "moulin")]

        for _ in range(6):  # 2 images × 3 étapes
            assert worker.run_once()
        view = client.get(f"/v1/runs/{first['id']}").json()
        assert view["state"] == "done" and (view["done"], view["total"]) == (2, 2)
        # Le premier fini, le second part avec ses propres réglages (figés à l'envoi).
        view = client.get(f"/v1/runs/{second['id']}").json()
        assert view["position"] is None and len(view["jobs"]) == 1
        job = client.get(f"/v1/jobs/{view['jobs'][0]}").json()
        assert job["request"]["seed"] == 10 and job["request"]["prompt"] == "un moulin"
        for _ in range(3):
            assert worker.run_once()
        assert client.get(f"/v1/runs/{second['id']}").json()["state"] == "done"
        assert client.get("/v1/runs").json() == {"running": [], "queued": []}


def test_annuler_un_lancement_en_attente(tmp_path):
    coord, client = setup(tmp_path)
    with client:
        first = submit(client)
        second = submit(client, seed=5)
        third = submit(client, seed=6)
        view = client.post(f"/v1/runs/{second['id']}/cancel").json()
        assert view["state"] == "cancelled" and view["jobs"] == []
        queue = client.get("/v1/runs").json()
        assert [r["id"] for r in queue["queued"]] == [third["id"]]
        assert queue["queued"][0]["position"] == 0
        # Le lancement en cours n'est pas touché.
        assert client.get(f"/v1/runs/{first['id']}").json()["state"] == "queued"
        assert len(coord.jobs) == 1


def test_arreter_le_lancement_en_cours_passe_au_suivant(tmp_path):
    coord, client = setup(tmp_path)
    with client:
        first = submit(client, images=3)
        second = submit(client, seed=8)
        assert client.post(f"/v1/runs/{first['id']}/cancel").json()["state"] == "cancelled"
        view = client.get(f"/v1/runs/{second['id']}").json()
        assert view["position"] is None and len(view["jobs"]) == 1
        assert [r["id"] for r in client.get("/v1/runs").json()["running"]] == [second["id"]]


def test_vider_la_file(tmp_path):
    coord, client = setup(tmp_path)
    with client:
        first = submit(client)
        waiting = [submit(client, seed=s) for s in (4, 5, 6)]
        assert client.post("/v1/runs/clear").json() == {"cancelled": 3}
        queue = client.get("/v1/runs").json()
        assert [r["id"] for r in queue["running"]] == [first["id"]] and queue["queued"] == []
        for run in waiting:
            assert client.get(f"/v1/runs/{run['id']}").json()["state"] == "cancelled"
        # Rien ne repart quand le lancement en cours s'arrête.
        client.post(f"/v1/runs/{first['id']}/cancel")
        assert client.get("/v1/runs").json() == {"running": [], "queued": []}
        assert len(coord.jobs) == 1


def test_tout_arreter_vide_aussi_la_file(tmp_path):
    coord, client = setup(tmp_path)
    with client:
        submit(client)
        submit(client, seed=4)
        assert client.post("/v1/jobs/cancel").json() == {"cancelled": 1}
        assert client.get("/v1/runs").json() == {"running": [], "queued": []}
        assert len(coord.jobs) == 1


def test_erreur_de_compilation_ne_met_rien_en_file(tmp_path):
    coord, client = setup(tmp_path)
    with client:
        submit(client)
        wf = basic()
        wf["nodes"]["2"]["widgets"]["prompt"] = " "
        assert client.post("/v1/runs", json=wf).status_code == 422
        assert client.get("/v1/runs").json()["queued"] == []


def test_mode_de_la_graine_dans_le_schema():
    denoise = next(n for n in nodes.schema({"models": []})["nodes"] if n["type"] == "Denoise")
    mode = next(w for w in denoise["widgets"] if w["name"] == "graine_mode")
    assert mode["kind"] == "combo" and mode["randomizes"] == "graine"
    assert mode["options"] == list(nodes.SEED_MODES) and mode["default"] == "aléatoire"
    # Le mode est l'affaire de l'éditeur : la graine envoyée est celle utilisée.
    wf = basic(seed=77)
    wf["nodes"]["3"]["widgets"]["graine_mode"] = "+1"
    out = compile_workflow(Workflow.model_validate(wf))["5"]
    assert [r.seed for r in out.requests] == [77]

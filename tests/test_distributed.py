"""Bout en bout sans GPU : API HTTP du coordinateur + workers avec un moteur factice."""

import io

import torch
from fastapi.testclient import TestClient
from PIL import Image

from fresque.coordinator import Coordinator, create_app
from fresque.protocol import GenerateRequest, StepKind, WorkerRegistration
from fresque.worker import GpuMonitor, Worker

ALL = [StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE]
MODEL = GenerateRequest(prompt="x").model


class FakeEngine:
    def __init__(self):
        self.calls = []
        self.released = 0

    def encode(self, prompt, timings):
        self.calls.append("encode")
        return torch.full((1, 4, 8), float(len(prompt)), dtype=torch.bfloat16)

    def denoise(self, embeds, *, width, height, steps, guidance, seed, timings, progress=None):
        self.calls.append("denoise")
        for i in range(steps):
            if progress:
                progress((i + 1) / steps)
        return embeds.float() + seed

    def decode(self, latents, timings):
        self.calls.append("decode")
        value = int(latents.flatten()[0].item()) % 256
        return Image.new("RGB", (8, 8), (value, 0, 0))

    def release_vram(self):
        self.released += 1


def make_worker(client, name, roles=ALL, **kw):
    reg = WorkerRegistration(name=name, roles=roles, model=MODEL, **kw)
    w = Worker("http://test", reg, FakeEngine(), lease_wait_s=0.2, client=client)
    w.base = ""  # TestClient : URL relatives
    w.register()
    return w


def test_generation_complete_via_http():
    with TestClient(create_app(Coordinator())) as client:
        w = make_worker(client, "pc")
        job = client.post("/v1/jobs", json={"prompt": "abc", "seed": 2}).json()
        for _ in range(3):
            assert w.run_once()
        view = client.get(f"/v1/jobs/{job['id']}").json()
        assert view["state"] == "done"
        assert [t["worker"] for t in view["tasks"]] == ["pc"] * 3
        png = client.get(view["image_url"]).content
        img = Image.open(io.BytesIO(png))
        assert img.getpixel((0, 0)) == (3 + 2, 0, 0)  # len("abc") + seed
        assert "fresque" in img.info
        # Le worker a réutilisé ses propres résultats sans les retélécharger.
        assert w.engine.calls == ["encode", "denoise", "decode"]


def test_etapes_reparties_entre_deux_workers():
    with TestClient(create_app(Coordinator())) as client:
        ali = make_worker(client, "ali", roles=[StepKind.ENCODE])
        pc = make_worker(client, "pc", roles=[StepKind.DENOISE, StepKind.DECODE])
        job = client.post("/v1/jobs", json={"prompt": "abcd"}).json()
        assert not pc.run_once()  # rien pour pc tant que l'encodage n'est pas fait
        assert ali.run_once()
        assert pc.run_once() and pc.run_once()
        view = client.get(f"/v1/jobs/{job['id']}").json()
        assert [t["worker"] for t in view["tasks"]] == ["ali", "pc", "pc"]
        assert view["state"] == "done"


def test_workers_visibles_et_openapi():
    with TestClient(create_app(Coordinator())) as client:
        make_worker(client, "pc", shared=True)
        workers = client.get("/v1/workers").json()
        assert workers[0]["name"] == "pc" and workers[0]["alive"] and workers[0]["shared"]
        paths = client.get("/openapi.json").json()["paths"]
        assert "/v1/jobs" in paths and "/v1/workers/{name}/lease" in paths


def test_pause_du_poste_partage():
    readings = iter([90, 90, 90, 10, 10])
    mon = GpuMonitor(busy_samples=3, idle_s=0.0, read=lambda: next(readings))
    with TestClient(create_app(Coordinator())) as client:
        w = make_worker(client, "pc", shared=True)
        w.monitor = mon
        for _ in range(3):
            w.heartbeat()
        assert w.paused and w.engine.released == 1
        assert client.get("/v1/workers").json()[0]["paused"]
        w.heartbeat()
        w.heartbeat()
        assert not w.paused


def test_pause_pendant_une_tache_libere_la_vram_apres():
    mon = GpuMonitor(busy_samples=3, read=lambda: 95)  # un jeu démarre
    with TestClient(create_app(Coordinator())) as client:
        w = make_worker(client, "pc", shared=True)
        w.monitor = mon
        with w._exec_lock:  # une tâche est en cours
            w.executing = True
            for _ in range(3):
                w.heartbeat()
            assert w.paused  # mesure par processus : fiable même pendant le calcul
            assert w.engine.released == 0  # pas de libération au milieu de la tâche
            w.executing = False
        w._release_if_pending()
        assert w.engine.released == 1


def test_worker_charge_un_autre_modele_a_la_demande(tmp_path):
    loaded = []

    def factory(model):
        loaded.append(model)
        engine = FakeEngine()
        engine.plan_text = f"plan de {model}"
        return engine

    with TestClient(create_app(Coordinator())) as client:
        reg = WorkerRegistration(name="ali", roles=ALL, model=MODEL)
        w = Worker("", reg, FakeEngine(), lease_wait_s=0.2, client=client,
                   engine_factory=factory, models_provider=lambda: [MODEL, "klein-9b"],
                   estimates_file=tmp_path / "ali.json")
        w.base = ""
        w.register()
        assert set(client.get("/v1/workers").json()[0]["models"]) == {MODEL, "klein-9b"}
        assert "klein-9b" in client.get("/v1/nodes").json()["nodes"][0]["widgets"][0]["options"]
        job = client.post("/v1/jobs", json={"prompt": "x", "model": "klein-9b"}).json()
        for _ in range(3):
            assert w.run_once()
        assert loaded == ["klein-9b"] and w.reg.model == "klein-9b"
        w.heartbeat()  # l'infobulle de la machine suit le modèle chargé
        assert client.get("/v1/workers").json()[0]["plan"] == "plan de klein-9b"
        assert client.get(f"/v1/jobs/{job['id']}").json()["state"] == "done"
        # Durées propres à chaque modèle.
        w._learn(StepKind.DENOISE, 9.0)
        saved = __import__("json").loads((tmp_path / "ali.json").read_text())
        assert saved["klein-9b"]["denoise"] == w.estimates[StepKind.DENOISE] > 2
        assert MODEL not in saved  # aucune mesure n'a été faite avec l'autre modèle


def test_estimations_conservees_d_un_demarrage_a_l_autre(tmp_path):
    path = tmp_path / "w.json"
    with TestClient(create_app(Coordinator())) as client:
        reg = WorkerRegistration(name="ali", roles=ALL, model=MODEL)
        w = Worker("", reg, FakeEngine(), lease_wait_s=0.2, client=client, estimates_file=path)
        w._learn(StepKind.ENCODE, 6.0)
        again = Worker("", reg.model_copy(), FakeEngine(), client=client, estimates_file=path)
        assert again.estimates[StepKind.ENCODE] == 6.0
        again.base = ""
        again.register()
        view = client.get("/v1/workers").json()[0]
        assert view["estimates"]["encode"] == 6.0


def test_coordinateur_redemarre_le_worker_se_reenregistre():
    app = create_app(Coordinator())
    with TestClient(app) as client:
        w = make_worker(client, "pc")
        app.state.coordinator.workers.clear()  # simule un redémarrage
        w.heartbeat()
        assert "pc" in app.state.coordinator.workers


# --- Voie d'encodage (encodeur sur CPU en parallèle du débruitage) ---------------------


class CpuEncoderEngine(FakeEngine):
    text_encoder_on_cpu = True


def make_pair(client, engine=None, **kw):
    reg = WorkerRegistration(name="pc", roles=ALL, model=MODEL, host="pc")
    main = Worker("", reg, engine or CpuEncoderEngine(), lease_wait_s=0.2, client=client, **kw)
    lane = main.encoder_lane(client=client)
    for w in (main, lane):
        w.base = ""
        w.register()
    return main, lane


def test_voie_d_encodage_et_worker_principal():
    with TestClient(create_app(Coordinator())) as client:
        main, lane = make_pair(client)
        assert main.reg.roles == [StepKind.DENOISE, StepKind.DECODE]
        assert lane.reg.name == "pc.encodage" and lane.reg.roles == [StepKind.ENCODE]
        assert lane.engine is main.engine
        job = client.post("/v1/jobs", json={"prompt": "abc"}).json()
        assert not main.run_once()  # l'encodage revient à la voie
        assert lane.run_once()
        assert main.run_once() and main.run_once()
        view = client.get(f"/v1/jobs/{job['id']}").json()
        assert view["state"] == "done"
        assert [t["worker"] for t in view["tasks"]] == ["pc.encodage", "pc", "pc"]
        assert main.engine.calls == ["encode", "denoise", "decode"]


def _runs_while_gpu_busy(main, lane) -> bool:
    """La voie termine-t-elle un encodage pendant qu'une étape occupe le GPU ?"""
    import threading

    done = threading.Event()
    with main._exec_lock:
        t = threading.Thread(target=lambda: lane.run_once() and done.set(), daemon=True)
        t.start()
        finished = done.wait(1.0)
    t.join(2.0)
    return finished


def test_encodage_cpu_en_parallele_du_gpu():
    with TestClient(create_app(Coordinator())) as client:
        main, lane = make_pair(client)
        client.post("/v1/jobs", json={"prompt": "abc"})
        assert _runs_while_gpu_busy(main, lane)


def test_encodeur_sur_gpu_attend_son_tour():
    with TestClient(create_app(Coordinator())) as client:
        main, lane = make_pair(client, engine=FakeEngine())
        client.post("/v1/jobs", json={"prompt": "abc"})
        assert not _runs_while_gpu_busy(main, lane)
        assert main.engine.calls == ["encode"]  # fait dès que le GPU s'est libéré


def test_changement_de_modele_par_la_voie_partage_le_moteur():
    loaded = []

    def factory(model):
        loaded.append(model)
        return CpuEncoderEngine()

    with TestClient(create_app(Coordinator())) as client:
        main, lane = make_pair(client, engine_factory=factory,
                               models_provider=lambda: [MODEL, "klein-9b"])
        job = client.post("/v1/jobs", json={"prompt": "x", "model": "klein-9b"}).json()
        assert lane.run_once()
        assert loaded == ["klein-9b"] and lane.reg.model == "klein-9b"
        assert main.engine is lane.engine
        assert main.run_once() and main.run_once()  # pas de second chargement
        assert loaded == ["klein-9b"] and main.reg.model == "klein-9b"
        assert client.get(f"/v1/jobs/{job['id']}").json()["state"] == "done"


def test_la_voie_suit_la_pause_du_worker_principal():
    with TestClient(create_app(Coordinator())) as client:
        main, lane = make_pair(client)
        main.paused = True
        lane.heartbeat()
        assert lane.paused
        names = {w["name"]: w["paused"] for w in client.get("/v1/workers").json()}
        assert names["pc.encodage"]


def test_arret_d_un_job_en_attente_et_en_cours():
    coord = Coordinator()
    with TestClient(create_app(coord)) as client:
        w = make_worker(client, "pc")
        first = client.post("/v1/jobs", json={"prompt": "a", "steps": 4}).json()
        second = client.post("/v1/jobs", json={"prompt": "b"}).json()
        assert w.run_once()  # encodage du premier job

        # Arrêt pendant le débruitage, à la première étape.
        engine = w.engine
        original = engine.denoise

        def denoise(*args, progress=None, **kw):
            client.post(f"/v1/jobs/{first['id']}/cancel")
            return original(*args, progress=progress, **kw)

        engine.denoise = denoise
        assert w.run_once()
        view = client.get(f"/v1/jobs/{first['id']}").json()
        assert view["state"] == "cancelled"
        assert engine.calls.count("decode") == 0
        assert coord.workers["pc"].busy_with is None  # worker libéré

        # Job en attente : arrêté sans être calculé ; plus rien à faire.
        r = client.post("/v1/jobs/cancel").json()
        assert r == {"cancelled": 1}
        assert client.get(f"/v1/jobs/{second['id']}").json()["state"] == "cancelled"
        engine.denoise = original
        assert not w.run_once()
        assert client.post(f"/v1/jobs/{second['id']}/cancel").json()["state"] == "cancelled"


def test_arret_apres_le_calcul_resultat_ignore():
    coord = Coordinator()
    with TestClient(create_app(coord)) as client:
        w = make_worker(client, "pc")
        job = client.post("/v1/jobs", json={"prompt": "a"}).json()
        original = w.engine.encode

        def encode(prompt, timings):  # pas de progression pendant l'encodage
            client.post(f"/v1/jobs/{job['id']}/cancel")
            return original(prompt, timings)

        w.engine.encode = encode
        assert w.run_once()  # la fin est refusée (410) sans erreur
        assert coord.workers["pc"].busy_with is None
        assert not w.run_once()


def test_resultat_renvoye_apres_une_coupure(monkeypatch):
    import httpx

    with TestClient(create_app(Coordinator())) as client:
        w = make_worker(client, "pc")
        job = client.post("/v1/jobs", json={"prompt": "abc"}).json()
        post, cuts = client.post, []

        def flaky(url, *a, **kw):
            if url.endswith("/complete") and len(cuts) < 2:
                cuts.append(url)
                raise httpx.ReadTimeout("coordinateur figé")
            return post(url, *a, **kw)

        monkeypatch.setattr(client, "post", flaky)
        monkeypatch.setattr(w._stop, "wait", lambda s: False)  # sans attendre
        assert w.run_once()
        assert len(cuts) == 2
        tasks = client.get(f"/v1/jobs/{job['id']}").json()["tasks"]
        assert tasks[0]["state"] == "done"

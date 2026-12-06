"""Charge des machines en direct et activation / désactivation des workers."""

import asyncio

from fastapi.testclient import TestClient

from fresque.coordinator import Coordinator, create_app
from fresque.protocol import GenerateRequest, Metrics, StepKind, WorkerRegistration
from fresque.worker import Worker

ALL = list(StepKind)
MODEL = GenerateRequest(prompt="x").model


class FakeSampler:
    def sample(self):
        return {"cpu": 50.0, "ram_used_mib": 8000, "ram_total_mib": 32000, "gpu": 90.0,
                "vram_used_mib": 12000, "vram_total_mib": 16000, "gpu_temp": 61.0}


def test_mesures_envoyees_puis_affichees(tmp_path):
    with TestClient(create_app(Coordinator(), workflows_dir=tmp_path)) as client:
        reg = WorkerRegistration(name="pc", roles=ALL, model=MODEL)
        w = Worker("", reg, None, client=client, sampler=FakeSampler())
        w.base = ""
        w.register()
        lane = Worker("", reg.model_copy(update={"name": "pc.encodage"}), None,
                      client=client, leader=w)
        assert lane._sampler is None  # une seule mesure par machine
        w.send_metrics()
        w.send_metrics()
        view = {v["name"]: v for v in client.get("/v1/workers").json()}
        assert view["pc"]["metrics"]["gpu"] == 90.0
        assert view["pc"]["history"] == [[50.0, 25.0, 90.0, 75.0]] * 2
        assert view["pc"]["enabled"] is True


def test_mesures_perimees_masquees():
    now = [0.0]
    c = Coordinator(clock=lambda: now[0])
    c.register(WorkerRegistration(name="pc", roles=ALL, model=MODEL))
    c.metrics("pc", Metrics(cpu=1, ram_used_mib=1, ram_total_mib=2))
    assert c.worker_views()[0].metrics is not None
    now[0] = 15.0
    assert c.worker_views()[0].metrics is None


def test_worker_desactive_ne_recoit_plus_rien(tmp_path):
    settings = tmp_path / "settings.json"

    async def scenario():
        c = Coordinator(settings_file=settings)
        for name in ("pc", "pc.encodage", "ali"):
            c.register(WorkerRegistration(name=name, roles=ALL, model=MODEL))
        assert c.set_enabled("pc", False) == ["pc", "pc.encodage"]
        job = c.submit(GenerateRequest(prompt="p"))
        assert await c.lease("pc", 0.05) is None
        assert await c.lease("pc.encodage", 0.05) is None
        task = await c.lease("ali", 0.05)
        assert task is not None and task.job_id == job.id
        views = {v.name: v.enabled for v in c.worker_views()}
        assert views == {"pc": False, "pc.encodage": False, "ali": True}

    asyncio.run(scenario())
    # Conservé d'un démarrage à l'autre, puis réactivé.
    c = Coordinator(settings_file=settings)
    assert c.disabled == {"pc", "pc.encodage"}
    c.register(WorkerRegistration(name="pc", roles=ALL, model=MODEL))
    c.set_enabled("pc", True)  # ses voies aussi, même pas encore reconnectées
    assert Coordinator(settings_file=settings).disabled == set()


def test_route_activation(tmp_path):
    with TestClient(create_app(Coordinator(), workflows_dir=tmp_path)) as client:
        client.post("/v1/workers", json={"name": "pc", "roles": ["encode"], "model": MODEL})
        r = client.put("/v1/workers/pc/enabled", json={"enabled": False})
        assert r.json() == {"workers": ["pc"], "enabled": False}
        assert client.get("/v1/workers").json()[0]["enabled"] is False
        assert client.put("/v1/workers/inconnu/enabled", json={"enabled": False}).status_code \
            == 404


def test_relecture_des_lora_demandee_depuis_l_editeur(tmp_path):
    found = {"a.safetensors": tmp_path / "a.safetensors"}
    coord = Coordinator()
    with TestClient(create_app(coord, workflows_dir=tmp_path)) as client:
        reg = WorkerRegistration(name="pc", roles=ALL, model=MODEL)
        w = Worker("", reg, None, client=client, loras_provider=lambda: dict(found))
        w.base = ""
        w.register()

        def lora_options():
            spec = next(n for n in client.get("/v1/nodes").json()["nodes"]
                        if n["type"] == "LoRA")
            return spec["widgets"][0]["options"]

        assert lora_options() == ["a.safetensors"]
        found["b.safetensors"] = tmp_path / "b.safetensors"  # nouveau fichier déposé
        w.heartbeat()
        assert lora_options() == ["a.safetensors"]  # relu au plus toutes les 30 s
        epoch = coord.request_rescan()
        assert coord.rescan_pending(epoch) == ["pc"]
        w.heartbeat()  # la réponse demande la relecture : second battement aussitôt
        assert coord.rescan_pending(epoch) == []
        assert lora_options() == ["a.safetensors", "b.safetensors"]
        # Sans attente (aucun worker en retard), la route renvoie le schéma à jour.
        r = client.post("/v1/nodes/rescan", params={"timeout_s": 0}).json()
        assert r["late"] == ["pc"]  # nouvelle demande, pas encore traitée
        assert any(n["type"] == "LoRA" for n in r["nodes"])
        w.heartbeat()
        assert coord.rescan_pending(coord.rescan_epoch) == []

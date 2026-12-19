"""Piloter une autre machine : réservation du GPU par machine, ordres en mode pull,
transferts par jeton, entraînement de LoRA sur une machine distante (simulé, sans GPU),
dossier d'images d'une autre machine, vue « Machines »."""

import asyncio
import json
import sys
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fresque import machines
from fresque.coordinator import Coordinator, create_app
from fresque.machines import AgentError, Agents, MachineAgent, Transfers
from fresque.protocol import GenerateRequest, Heartbeat, WorkerRegistration
from fresque.training import dataset as ds
from fresque.training import trainer as tr

MODEL = GenerateRequest(prompt="x").model


def reg(name, host):
    return WorkerRegistration(name=name, roles=["encode", "denoise", "decode"], model=MODEL,
                              host=host, hardware={"gpu": f"GPU de {host}"})


# --- Réservation du GPU par machine -----------------------------------------------------


def test_reservation_d_une_machine_laisse_les_autres_generer():
    c = Coordinator()
    c.register(reg("pc", "PC"))
    c.register(reg("pc.encodage", "PC"))
    c.register(reg("ali", "ALI"))
    c.set_hold("Entraînement d'un LoRA", 60, host="ALI")
    assert c.heartbeat("ali", Heartbeat()).hold == "Entraînement d'un LoRA"
    assert c.heartbeat("pc", Heartbeat()).hold is None
    assert c.heartbeat("pc.encodage", Heartbeat()).hold is None
    assert c.held_hosts() == {"ALI": "Entraînement d'un LoRA"}
    c.clear_hold()  # la réservation générale (absente) ne lève pas celle d'Ali
    assert c.hold_reason("ALI") == "Entraînement d'un LoRA"
    c.clear_hold("ALI")
    assert c.hold_reason("ALI") is None
    c.set_hold("tout", 60)  # ancienne forme : toutes les machines
    assert c.heartbeat("pc", Heartbeat()).hold == "tout"


def test_route_de_reservation_par_machine():
    with TestClient(create_app(Coordinator())) as client:
        coord = client.app.state.coordinator
        coord.register(reg("pc", "PC"))
        coord.register(reg("ali", "ALI"))
        r = client.post("/v1/gpu/hold", json={"reason": "essai", "seconds": 30, "host": "ALI"})
        assert [w["name"] for w in r.json()["workers"]] == ["ali"]
        assert coord.hold_reason("PC") is None and coord.hold_reason("ALI") == "essai"
        assert client.delete("/v1/gpu/hold", params={"host": "ALI"}).status_code == 204
        assert coord.hold_reason("ALI") is None


def test_gpuhold_reserve_seulement_sa_machine(monkeypatch):
    import httpx

    sent = []

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"workers": []}

    monkeypatch.setattr(httpx, "post", lambda url, json=None, **kw: sent.append(json) or Reply())
    monkeypatch.setattr(httpx, "delete", lambda url, params=None, **kw: sent.append(params))
    monkeypatch.setattr(tr.time, "sleep", lambda s: None)
    with tr.GpuHold("http://pc:8420") as hold:
        assert hold.active
    assert sent[0]["host"] == hold.host and sent[1] == {"host": hold.host}


# --- Ordres et transferts -------------------------------------------------------------------


def test_ordre_attendu_par_l_agent_puis_repondu():
    async def scenario():
        agents = Agents()
        with pytest.raises(AgentError):  # agent jamais vu : injoignable
            agents.send("ALI", "browse")
        await agents.wait("ALI", {"gpu": "RTX"}, 0)
        call = asyncio.create_task(agents.call("ALI", "browse", {"path": "/"}, timeout_s=5))
        await asyncio.sleep(0)
        cmds = await agents.wait("ALI", None, 1)
        assert [c["op"] for c in cmds] == ["browse"] and cmds[0]["args"] == {"path": "/"}
        agents.answer(cmds[0]["id"], True, {"dirs": []})
        assert await call == {"dirs": []}
        assert agents.info["ALI"] == {"gpu": "RTX"}

    asyncio.run(scenario())


def test_transferts_limites_au_jeton(tmp_path):
    t = Transfers()
    (tmp_path / "a.png").write_bytes(b"x")
    read = t.grant(files={"a.png": tmp_path / "a.png"})
    assert t.path(read, "a.png", write=False) == tmp_path / "a.png"
    with pytest.raises(AgentError):
        t.path(read, "b.png", write=False)
    with pytest.raises(AgentError):
        t.path(read, "a.png", write=True)  # jeton de lecture
    write = t.grant(directory=tmp_path / "loras", write=True, names={"z.safetensors"})
    assert t.path(write, "z.safetensors", write=True).name == "z.safetensors"
    with pytest.raises(AgentError):
        t.path(write, "autre.safetensors", write=True)
    free = t.grant(directory=tmp_path / "samples", write=True)
    with pytest.raises(AgentError):
        t.path(free, "../../evil.txt", write=True)
    t.revoke(write)
    with pytest.raises(AgentError):
        t.path(write, "z.safetensors", write=True)
    with pytest.raises(AgentError):
        t.path("inconnu", "a.png", write=False)


# --- Entraînement sur une autre machine (bout en bout, sans GPU) -------------------------------

# Remplace `fresque train-lora` : décrit les images, écrit un échantillon, un statut
# « terminé » et le LoRA, comme le vrai entraînement.
FAKE_TRAIN = r"""
import json, os, sys, time
from pathlib import Path
d = Path(sys.argv[1])
p = json.loads((d / "project.json").read_text(encoding="utf-8"))
assert all((Path(p["folder"]) / i["file"]).is_file() for i in p["images"] if i["include"])
for i in p["images"]:
    i["caption"] = i["caption"] or "a zorblin on a table"
(d / "project.json").write_text(json.dumps(p), encoding="utf-8")
(d / "samples").mkdir(exist_ok=True)
(d / "samples" / "pas00002_0.jpg").write_bytes(b"jpeg")
(d / "lora").mkdir(exist_ok=True)
(d / "lora" / "zorblin.safetensors").write_bytes(b"lora" * 10)
print("entraînement simulé")
st = {"action": "all", "state": "done", "pid": os.getpid(), "step": 2, "steps": 2,
      "losses": [[1, 0.7], [2, 0.6]], "lora": "zorblin.safetensors", "error": None,
      "samples": [{"step": 2, "files": ["pas00002_0.jpg"], "size": [512, 512]}],
      "message": "LoRA enregistré", "updated": time.time(), "started": time.time()}
(d / "status.json").write_text(json.dumps(st), encoding="utf-8")
"""


class Cfg:
    def __init__(self, base):
        self.training_path = base / "training"
        self.models_path = base / "models"
        self.models_extra_paths = []


def synthetic_images(folder, n=3):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        Image.new("RGB", (64 + i, 64), (200, 40 * i, 90)).save(folder / f"z{i}.png")


@pytest.fixture
def setup(tmp_path):
    pc = tmp_path / "pc"
    (pc / "models" / "loras").mkdir(parents=True)
    config = tmp_path / "config.yaml"
    config.write_text(f"models:\n  path: {(pc / 'models').as_posix()}\n", encoding="utf-8")
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf",
                     training_dir=pc / "training", config_path=config)
    with TestClient(app) as client:
        agent = MachineAgent("", Cfg(tmp_path / "ali"), host="ALI", http=client,
                             wait_s=0.5)
        agent.train_command = lambda name, directory, *a: [sys.executable, "-c", FAKE_TRAIN,
                                                           str(directory)]
        thread = threading.Thread(target=agent.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 5
        while not app.state.agents.connected("ALI") and time.monotonic() < deadline:
            time.sleep(0.05)
        yield client, agent, pc, tmp_path
        agent.stop()
        thread.join(5)  # pas de requête en cours quand le client de test se ferme


def wait_for(predicate, timeout_s=20.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def test_entrainement_distant_bout_en_bout(setup):
    client, agent, pc, tmp = setup
    synthetic_images(tmp / "images")
    r = client.post("/v1/training/projects", json={"name": "zorblin",
                                                   "folder": str(tmp / "images")})
    assert r.status_code == 201
    machines = client.get("/v1/machines").json()
    assert any(m["host"] == "ALI" and m["agent"] for m in machines)
    r = client.post("/v1/training/projects/zorblin/run",
                    json={"action": "all", "machine": "ALI"})
    assert r.status_code == 200, r.text
    assert r.json()["machine"] == "ALI"
    lora = pc / "models" / "loras" / "zorblin.safetensors"
    assert wait_for(lambda: lora.is_file() and not client.get(
        "/v1/training/projects/zorblin/status").json()["running"])
    st = client.get("/v1/training/projects/zorblin/status").json()
    assert st["status"]["state"] == "done" and st["status"]["machine"] == "ALI"
    assert st["status"]["pid"] is None  # un pid d'une autre machine ne veut rien dire ici
    assert set(st["captions"].values()) == {"a zorblin on a table"}  # descriptions revenues
    assert (pc / "training" / "zorblin" / "samples" / "pas00002_0.jpg").read_bytes() == b"jpeg"
    assert lora.read_bytes() == b"lora" * 10
    assert "entraînement simulé" in client.get("/v1/training/projects/zorblin/log").text
    # Les images ont été envoyées à Ali, dans un dossier à part (projets d'Ali intacts).
    assert (tmp / "ali" / "training" / "_distant" / "zorblin" / "images" / "z0.png").is_file()
    assert not client.app.state.transfers.grants  # jetons révoqués à la fin


def test_dossier_d_images_d_une_autre_machine(setup):
    client, agent, pc, tmp = setup
    folder = tmp / "ali_datasets" / "zorblin"
    synthetic_images(folder, 2)
    r = client.get("/v1/machines/ALI/browse", params={"path": str(folder.parent)})
    assert r.status_code == 200 and r.json()["dirs"][0]["name"] == "zorblin"
    r = client.post("/v1/training/projects", json={"name": "ailleurs", "folder": str(folder),
                                                   "machine": "ALI"})
    assert r.status_code == 201, r.text
    p = r.json()
    assert len(p["images"]) == 2 and p["machine"] == "ALI"
    assert p["source"] == {"host": "ALI", "path": str(folder)}
    assert (pc / "training" / "ailleurs" / "images" / "z1.png").is_file()


def test_entrainement_refuse_si_la_machine_est_injoignable(setup):
    client, agent, pc, tmp = setup
    synthetic_images(tmp / "images")
    client.post("/v1/training/projects", json={"name": "z", "folder": str(tmp / "images")})
    r = client.post("/v1/training/projects/z/run", json={"machine": "INCONNUE"})
    assert r.status_code == 503


def test_vue_machines(setup):
    client, agent, pc, tmp = setup
    coord = client.app.state.coordinator
    coord.register(reg("pc", coord.host))
    coord.register(reg("ali.encodage", "ALI"))  # voie enregistrée avant le worker
    coord.register(reg("ali", "ALI"))
    assert wait_for(lambda: client.app.state.agents.info.get("ALI") is not None)
    machines = {m["host"]: m for m in client.get("/v1/machines").json()}
    assert machines[coord.host]["local"] and machines[coord.host]["state"] == "libre"
    ali = machines["ALI"]
    assert ali["gpu"] == "GPU de ALI" and ali["agent"] and not ali["local"]
    assert ali["name"] == "ali"
    # Aucun modèle sur la machine simulée : il manque ceux de l'entraînement.
    assert ali["requirements"]["ready"] is False
    assert {i["key"] for i in ali["requirements"]["items"]} >= {"base", "text_encoder", "pup"}
    coord.set_hold("Entraînement d'un LoRA", 60, host="ALI")
    machines = {m["host"]: m for m in client.get("/v1/machines").json()}
    assert machines["ALI"]["state"] == "entraîne"
    assert machines[coord.host]["state"] == "libre"


def test_copie_des_modeles_rien_a_copier(setup):
    client, agent, pc, tmp = setup
    assert wait_for(lambda: client.app.state.agents.info.get("ALI") is not None)
    r = client.post("/v1/machines/ALI/copy-models")
    assert r.status_code == 409  # absents ici aussi
    assert "absents ici aussi" in r.json()["detail"]


def test_copie_d_un_modele_vers_la_machine(setup, tmp_path):
    client, agent, pc, tmp = setup
    src = tmp_path / "pup.gguf"
    src.write_bytes(b"g" * 3000)
    token = client.app.state.transfers.grant(files={"diffusion_models/pup.gguf": src})
    agent.op_copy_models(token, [{"rel": "diffusion_models/pup.gguf", "size": 3000}])
    assert (tmp / "ali" / "models" / "diffusion_models" / "pup.gguf").read_bytes() == b"g" * 3000
    assert agent.copy["state"] == "terminée"


def test_projet_garde_machine_et_source(tmp_path):
    synthetic_images(tmp_path / "img", 1)
    directory, p = ds.open_project(tmp_path / "t", "x", tmp_path / "img")
    p.machine, p.source = "ALI", {"host": "ALI", "path": "/data/x"}
    p.save(directory)
    again = ds.Project.load(directory)
    assert again.machine == "ALI" and again.source == {"host": "ALI", "path": "/data/x"}
    raw = json.loads((directory / ds.PROJECT_FILE).read_text(encoding="utf-8"))
    raw.pop("machine"), raw.pop("source")  # ancien projet : défauts
    assert ds.Project.from_dict(raw).machine == ""


def test_termine_la_bas_mais_lora_pas_encore_arrive(setup):
    client, agent, pc, tmp = setup
    synthetic_images(tmp / "images", 1)
    client.post("/v1/training/projects", json={"name": "z", "folder": str(tmp / "images")})
    job = client.app.state.training.remote.new("z", "ALI", "all")
    done = {"state": "done", "lora": "z.safetensors", "step": 2, "steps": 2}
    client.post(f"/v1/training/remote/{job.token}", json={"status": done, "finished": False})
    st = client.get("/v1/training/projects/z/status").json()
    assert st["running"] and st["status"]["state"] == "finishing"
    r = client.post(f"/v1/training/remote/{job.token}", json={"status": done, "finished": True})
    assert r.json() == {"stop": False}
    st = client.get("/v1/training/projects/z/status").json()
    assert not st["running"] and st["status"]["state"] == "done"
    assert client.post(f"/v1/training/remote/{job.token}x", json={}).status_code == 404


# --- Coupures : l'application principale ou l'agent redémarre pendant l'entraînement ----------


class Coupable:
    """Client HTTP de l'agent dont on peut couper les envois d'avancement (PC éteint),
    et rebrancher sur une autre application (Fresque relancé sur le PC)."""

    def __init__(self, client):
        self.client, self.down = client, False

    def __getattr__(self, name):
        return getattr(self.client, name)

    def post(self, url, *a, **kw):
        if self.down and "/training/remote/" in url:
            raise httpx.ConnectError("application injoignable")
        return self.client.post(url, *a, **kw)

    def put(self, url, *a, **kw):
        if self.down:
            raise httpx.ConnectError("application injoignable")
        return self.client.put(url, *a, **kw)


def start_agent(tmp, http):
    agent = MachineAgent("", Cfg(tmp / "ali"), host="ALI", http=http, wait_s=0.3)
    agent.train_command = lambda name, directory, *a: [sys.executable, "-c", FAKE_TRAIN,
                                                       str(directory)]
    thread = threading.Thread(target=agent.run, daemon=True)
    thread.start()
    return agent, thread


@pytest.fixture
def coupure(setup, monkeypatch):
    client, agent, pc, tmp = setup
    monkeypatch.setattr(machines, "SYNC_EVERY_S", 0.1)
    monkeypatch.setattr(machines, "SYNC_RETRY_MAX_S", 0.3)
    agent.stop()  # remplacé par un agent au client coupable
    time.sleep(0.8)
    http = Coupable(client)
    http.down = True
    agent, thread = start_agent(tmp, http)
    assert wait_for(lambda: client.app.state.agents.connected("ALI"))
    synthetic_images(tmp / "images")
    client.post("/v1/training/projects", json={"name": "zorblin", "folder": str(tmp / "images")})
    r = client.post("/v1/training/projects/zorblin/run", json={"action": "all", "machine": "ALI"})
    assert r.status_code == 200, r.text
    ali = tmp / "ali" / "training" / "_distant" / "zorblin"
    # Fini là-bas, mais rien n'a pu revenir : le LoRA attend sur Ali.
    assert wait_for(lambda: (tr.read_status(ali) or {}).get("state") == "done")
    time.sleep(0.5)
    assert not (pc / "models" / "loras" / "zorblin.safetensors").exists()
    assert not json.loads((ali / machines.RUN_FILE).read_text(encoding="utf-8"))["delivered"]
    yield client, http, agent, thread, pc, tmp, ali
    agent.stop()
    thread.join(5)


def test_application_relancee_pendant_l_entrainement(coupure):
    client, http, agent, thread, pc, tmp, ali = coupure
    assert (pc / "training" / "_distants.json").is_file()  # suivi gardé sur disque
    # Fresque relancé sur le PC : nouvelle application, même dossier d'entraînement.
    app2 = create_app(Coordinator(), workflows_dir=tmp / "wf2", training_dir=pc / "training",
                      config_path=tmp / "config.yaml")
    with TestClient(app2) as client2:
        assert len(app2.state.transfers.grants) == 3  # jetons repris
        http.client, http.down = client2, False
        lora = pc / "models" / "loras" / "zorblin.safetensors"
        assert wait_for(lambda: lora.is_file() and json.loads(
            (ali / machines.RUN_FILE).read_text(encoding="utf-8"))["delivered"])
        assert lora.read_bytes() == b"lora" * 10
        st = client2.get("/v1/training/projects/zorblin/status").json()
        assert st["status"]["state"] == "done" and not st["running"]
        assert set(st["captions"].values()) == {"a zorblin on a table"}
        assert "entraînement simulé" in client2.get("/v1/training/projects/zorblin/log").text
        assert not (pc / "training" / "_distants.json").exists()  # plus rien en cours
        agent.stop()
        thread.join(5)


def test_agent_relance_reprend_le_suivi(coupure):
    client, http, agent, thread, pc, tmp, ali = coupure
    agent.stop()  # Fresque redémarré sur Ali (mise à jour, reboot)
    thread.join(5)
    http.down = False
    agent2, thread2 = start_agent(tmp, http)
    try:
        lora = pc / "models" / "loras" / "zorblin.safetensors"
        assert wait_for(lambda: lora.is_file() and not client.get(
            "/v1/training/projects/zorblin/status").json()["running"])
        assert client.get("/v1/training/projects/zorblin/status").json()["status"]["state"] \
            == "done"
        assert (pc / "training" / "zorblin" / "samples" / "pas00002_0.jpg").is_file()
        assert wait_for(lambda: json.loads(
            (ali / machines.RUN_FILE).read_text(encoding="utf-8"))["delivered"])
    finally:
        agent2.stop()
        thread2.join(5)


def test_transfert_exporte_puis_restaure(tmp_path):
    t = Transfers()
    tok = t.grant(directory=tmp_path, write=True, names={"a.safetensors"}, ttl_s=100)
    t2 = Transfers()
    t2.restore(tok, json.loads(json.dumps(t.export(tok))))
    assert t2.path(tok, "a.safetensors", write=True) == (tmp_path / "a.safetensors").resolve()
    expired = t.export(tok) | {"expires_at": time.time() - 1}
    t3 = Transfers()
    t3.restore(tok, expired)
    assert not t3.grants


def test_travail_oublie_par_l_application_le_lora_reste_la_bas(coupure):
    client, http, agent, thread, pc, tmp, ali = coupure
    (pc / "training" / "_distants.json").unlink()  # application relancée sans ce suivi
    app2 = create_app(Coordinator(), workflows_dir=tmp / "wf2", training_dir=pc / "training",
                      config_path=tmp / "config.yaml")
    with TestClient(app2) as client2:
        http.client, http.down = client2, False
        assert wait_for(lambda: json.loads(
            (ali / machines.RUN_FILE).read_text(encoding="utf-8"))["delivered"])
        assert (ali / "lora" / "zorblin.safetensors").is_file()  # gardé sur Ali
        agent.stop()
        thread.join(5)

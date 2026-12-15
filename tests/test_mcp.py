"""Serveur MCP : protocole, outils relayés vers l'API, workflows enregistrés — sans GPU."""

import io
import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_background import ROLES, FakeRemover
from test_distributed import MODEL, FakeEngine
from test_mesh3d import GLB, FakePipe, fake_export  # noqa: F401 — fixture
from test_mesh3d import _worker as worker_3d
from test_references import png

from fresque import nodes
from fresque.coordinator import Coordinator, create_app
from fresque.mcp_server import (
    TOOLS,
    CallContext,
    Fresque,
    Server,
    ToolError,
    Tools,
    graph_to_workflow,
)
from fresque.protocol import WorkerRegistration
from fresque.worker import Worker

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"
SPECS = {n["type"]: n for n in nodes.schema()["nodes"]}


@pytest.fixture
def env(tmp_path):
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf", inputs_dir=tmp_path / "in",
                     outputs_dir=tmp_path / "out")
    with TestClient(app) as client:
        fresque = Fresque("http://testserver", tmp_path / "jeu", tmp_path / "out")
        fresque.http = client
        reg = WorkerRegistration(name="pc", roles=ROLES, model=MODEL)
        worker = Worker("", reg, FakeEngine(), lease_wait_s=0.2, client=client,
                        remover_factory=FakeRemover)
        worker.base = ""
        worker.register()
        yield Tools(fresque), worker, tmp_path


def work(worker):
    while worker.run_once():
        pass


def call(tools, tool, **args):
    """Appel comme le ferait un client MCP : résultat du protocole (content…)."""
    server = Server(tools, out=io.BytesIO())
    return server.call_tool(tool, args, CallContext())


def result(out):
    assert not out.get("isError"), out
    return json.loads(out["content"][0]["text"])


def rpc(server, *messages):
    out = io.BytesIO()
    server.out = out
    stream = io.BytesIO(b"".join(json.dumps(m).encode() + b"\n" for m in messages))
    server.serve(stream)
    return [json.loads(line) for line in out.getvalue().splitlines()]


# --- Protocole -------------------------------------------------------------------------


def test_initialisation_et_liste_des_outils(env):
    tools, _, _ = env
    replies = rpc(Server(tools),
                  {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                   "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                              "clientInfo": {"name": "test", "version": "1"}}},
                  {"jsonrpc": "2.0", "method": "notifications/initialized"},
                  {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                  {"jsonrpc": "2.0", "id": 3, "method": "ping"},
                  {"jsonrpc": "2.0", "id": 4, "method": "resources/list"})
    by_id = {r["id"]: r for r in replies}
    assert by_id[1]["result"]["protocolVersion"] == "2025-06-18"
    assert by_id[1]["result"]["serverInfo"]["name"] == "fresque"
    names = {t["name"] for t in by_id[2]["result"]["tools"]}
    assert {"generate_image", "image_to_3d", "text_to_3d", "run_workflow"} <= names
    assert by_id[3]["result"] == {}
    assert by_id[4]["error"]["code"] == -32601


def test_schemas_des_outils_valides():
    for tool in TOOLS:
        schema = tool["inputSchema"]
        assert schema["type"] == "object"
        assert set(schema["required"]) <= set(schema["properties"]), tool["name"]


def test_fresque_arrete_erreur_lisible(tmp_path):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    tools = Tools(Fresque("http://127.0.0.1:1", tmp_path, None,
                          transport=httpx.MockTransport(refuse)))
    out = call(tools, "fresque_status")
    assert out["isError"] and "Start the application" in out["content"][0]["text"]


# --- Génération --------------------------------------------------------------------------


def test_image_generee_copiee_a_destination(env):
    tools, worker, tmp = env
    started = result(call(tools, "generate_image", prompt="un coffre", width=512, height=512,
                          seed=7, wait=False))
    assert started[0]["state"] == "queued"
    work(worker)
    out = call(tools, "get_result", id=started[0]["id"], destination="sprites/coffre.png")
    info = result(out)[0]
    assert info["state"] == "done" and info["seed"] == 7
    path = Path(info["image"])
    assert path == (tmp / "jeu" / "sprites" / "coffre.png").resolve() and path.is_file()
    assert out["content"][1]["type"] == "image"  # aperçu
    job = tools.f.get(f"/v1/jobs/{info['id']}")
    assert job["request"]["prefix"] == "un coffre"
    assert job["request"]["width"] == 512


def test_variantes_detourees_sans_destination(env):
    tools, worker, tmp = env
    started = result(call(tools, "generate_image", prompt="potion", count=2, seed=10,
                          transparent=True, wait=False))
    work(worker)
    infos = [result(call(tools, "get_result", id=s["id"], preview=False))[0] for s in started]
    assert [i["seed"] for i in infos] == [10, 11]
    for info in infos:
        # Sans destination : le fichier enregistré par Fresque.
        path = Path(info["image"])
        assert path.is_relative_to((tmp / "out").resolve()) and path.is_file()
        assert Image.open(path).mode == "RGBA"


def test_reference_envoyee_et_dossier_de_destination(env):
    tools, worker, tmp = env
    ref = tmp / "jeu" / "heros.png"
    ref.parent.mkdir(parents=True)
    ref.write_bytes(png(32, 32))
    started = result(call(tools, "generate_image", prompt="le héros de dos",
                          references=[str(ref)], wait=False))
    job = tools.f.get(f"/v1/jobs/{started[0]['id']}")
    assert len(job["request"]["images"]) == 1
    tools.f.post(f"/v1/jobs/{started[0]['id']}/cancel")
    # Dossier de destination : le fichier y prend le nom donné par Fresque.
    started = result(call(tools, "generate_image", prompt="le héros", wait=False))
    work(worker)
    info = result(call(tools, "get_result", id=started[0]["id"], destination="poses"))[0]
    assert Path(info["image"]).parent == (tmp / "jeu" / "poses").resolve()


def test_image_introuvable(env):
    tools, _, _ = env
    out = call(tools, "process_image", image="absente.png", transparent=True)
    assert out["isError"] and "image not found" in out["content"][0]["text"]


def test_demandes_3d(env):
    tools, _, tmp = env
    (tmp / "jeu").mkdir()
    (tmp / "jeu" / "lampe.png").write_bytes(png(32, 32))
    started = result(call(tools, "image_to_3d", image="lampe.png", faces=30000,
                          views=["lampe.png"], wait=False))
    req = tools.f.get(f"/v1/jobs/{started[0]['id']}")["request"]
    assert req["source_image"] and req["mesh3d"]["faces"] == 30000
    assert len(req["mesh3d"]["views"]) == 1
    started = result(call(tools, "text_to_3d", prompt="un tonneau", texture=1024,
                          destination="props/tonneau.glb", wait=False))
    req = tools.f.get(f"/v1/jobs/{started[0]['id']}")["request"]
    assert req["prompt"] == "un tonneau" and req["mesh3d"]["texture"] == 1024
    assert req["prefix"] == "tonneau"


def test_annulation(env):
    tools, _, _ = env
    started = result(call(tools, "generate_image", prompt="x", wait=False))
    assert result(call(tools, "cancel", id=started[0]["id"])) == "cancelled"


def test_etat_de_fresque(env):
    tools, _, _ = env
    status = result(call(tools, "fresque_status"))
    assert status["machines"][0]["name"] == "pc" and MODEL in status["models"]


# --- Workflows enregistrés -------------------------------------------------------------


def test_graphe_enregistre_vers_format_d_execution():
    doc = json.loads((WORKFLOWS / "Objet 3D.json").read_text(encoding="utf-8"))
    wf = graph_to_workflow(doc, SPECS)
    by_type = {n["type"]: n for n in wf["nodes"].values()}
    assert by_type["EncodePrompt"]["widgets"]["prompt"].startswith("une petite lanterne")
    assert by_type["Denoise"]["widgets"]["largeur"] == 1024
    # Ancienne case « graine aléatoire » cochée : graine tirée au sort.
    assert by_type["Denoise"]["widgets"]["graine_mode"] == "aléatoire"
    assert by_type["ImageTo3D"]["inputs"]["image"]["output"] == "image"
    from fresque.workflow import Workflow, compile_workflow

    compile_workflow(Workflow.model_validate(wf))


def test_boutons_de_l_editeur_sautes():
    spec = {"T": {"type": "T", "widgets": [
        {"name": "image", "kind": "combo", "upload": True, "default": ""},
        {"name": "lot", "kind": "images", "default": []},
        {"name": "force", "kind": "float", "default": 0.5}]}}
    doc = {"graph": {"nodes": [{"id": 1, "type": "X/T",
                                "widgets_values": ["a.png", None, ["b"], None, None, 0.8]}],
                     "links": []}}
    assert graph_to_workflow(doc, spec)["nodes"]["1"]["widgets"] == {
        "image": "a.png", "lot": ["b"], "force": 0.8}


def test_reglage_inconnu():
    doc = json.loads((WORKFLOWS / "Objet 3D.json").read_text(encoding="utf-8"))
    with pytest.raises(ToolError, match="unknown setting"):
        graph_to_workflow(doc, SPECS, {"99.prompt": "x"})


def test_workflow_lance_avec_reglages(env):
    tools, worker, tmp = env
    doc = json.loads((WORKFLOWS / "Objet 3D.json").read_text(encoding="utf-8"))
    simple = {"fresque": doc["fresque"], "graph": {
        **doc["graph"],
        "nodes": [n for n in doc["graph"]["nodes"] if "3D" not in n["type"]],
        "links": [link for link in doc["graph"]["links"] if link[5] != "IMAGE" or link[3] == 5],
    }}
    tools.f.request("PUT", "/v1/workflows/sprite", json=simple)
    assert "sprite" in json.dumps(result(call(tools, "list_workflows")))
    described = result(call(tools, "describe_workflow", name="sprite"))
    encode = next(n for n in described["nodes"] if n["type"] == "EncodePrompt")
    started = result(call(tools, "run_workflow", name="sprite", wait=False, overrides={
        f"{encode['id']}.prompt": "une épée", "graine_mode": "fixe", "graine": 5,
        "largeur": 512, "hauteur": 512}))
    work(worker)
    info = result(call(tools, "get_result", id=started["id"], destination=str(tmp / "assets")))
    assert info["state"] == "done" and len(info["files"]) == 1
    assert Path(info["files"][0]).parent == tmp / "assets"
    job = tools.f.get(f"/v1/runs/{started['id']}")["jobs"][0]
    req = tools.f.get(f"/v1/jobs/{job}")["request"]
    assert req["prompt"] == "une épée" and req["seed"] == 5 and req["width"] == 512


def test_attente_du_resultat_avec_progression(env):
    import threading

    tools, worker, tmp = env
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            worker.run_once()

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        progress = []
        ctx = CallContext(notify=lambda *p: progress.append(p))
        infos, contents = tools.generate_image(
            {"prompt": "un bouclier", "destination": str(tmp / "a" / "bouclier.png")}, ctx)
    finally:
        stop.set()
        thread.join(5)
    assert infos[0]["state"] == "done" and Path(infos[0]["image"]).is_file()
    assert contents and contents[0]["type"] == "image"


@pytest.mark.usefixtures("fake_export")
def test_glb_et_image_copies(tmp_path):

    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf", inputs_dir=tmp_path / "in",
                     outputs_dir=tmp_path / "out")
    with TestClient(app) as client:
        fresque = Fresque("http://testserver", tmp_path, tmp_path / "out")
        fresque.http = client
        tools = Tools(fresque)
        worker = worker_3d(client, FakePipe())
        (tmp_path / "lampe.png").write_bytes(png(32, 32))
        a = result(call(tools, "text_to_3d", prompt="un tonneau", wait=False))
        b = result(call(tools, "image_to_3d", image="lampe.png", wait=False))
        work(worker)
        info = result(call(tools, "get_result", id=a[0]["id"], destination="props/tonneau.glb"))
        assert Path(info[0]["model"]).read_bytes() == GLB
        assert Path(info[0]["image"]) == (tmp_path / "props" / "tonneau.png").resolve()
        info = result(call(tools, "get_result", id=b[0]["id"], destination="props"))
        assert Path(info[0]["model"]).parent == (tmp_path / "props").resolve()
        assert "image" not in info[0]  # image envoyée : seul le GLB compte


def test_attente_plafonnee_puis_get_result(env):
    """--max-wait : l'appel rend l'identifiant avant que le client ne le coupe."""
    tools, worker, tmp = env
    tools.max_wait = 1
    init = rpc(Server(tools), {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                               "params": {"protocolVersion": "2025-06-18"}})
    assert "at most 1 s" in init[0]["result"]["instructions"]
    t0 = time.monotonic()
    started = result(call(tools, "generate_image", prompt="coffre", timeout=600,
                          destination="coffre.png"))[0]
    assert time.monotonic() - t0 < 10
    assert "get_result" in started["hint"] and started["id"] in started["hint"]
    work(worker)
    done = result(call(tools, "get_result", id=started["id"], destination="coffre.png"))
    assert done[0]["state"] == "done" and (tmp / "jeu" / "coffre.png").is_file()

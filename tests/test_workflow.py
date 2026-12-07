"""Nœuds, compilation des workflows, exécution suivie et stockage — sans GPU."""

import pytest
from fastapi.testclient import TestClient
from test_distributed import FakeEngine

from fresque import nodes
from fresque.coordinator import Coordinator, create_app
from fresque.protocol import GenerateRequest, StepKind, WorkerRegistration
from fresque.worker import Worker
from fresque.workflow import CompileError, Workflow, WorkflowStore, compile_workflow


def basic(prompt="un phare", images=1, seed=3):
    """Workflow minimal : modèle → encodage → débruitage → VAE → enregistrement."""
    return {
        "nodes": {
            "1": {"type": "LoadModel", "widgets": {"modele": nodes.DEFAULT_MODEL}},
            "2": {"type": "EncodePrompt", "widgets": {"prompt": prompt},
                  "inputs": {"modele": {"node": "1", "output": "modele"}}},
            "3": {"type": "Denoise",
                  "widgets": {"largeur": 512, "hauteur": 768, "etapes": 4, "guidage": 1.0,
                              "graine": seed, "images": images},
                  "inputs": {"conditionnement": {"node": "2", "output": "conditionnement"}}},
            "4": {"type": "DecodeVAE", "inputs": {"latent": {"node": "3", "output": "latent"}}},
            "5": {"type": "SaveImage", "widgets": {"prefixe": "test"},
                  "inputs": {"image": {"node": "4", "output": "image"}}},
        }
    }


def test_schema_expose_les_noeuds_et_leurs_ports():
    s = nodes.schema({"models": ["a/b"]})
    by_type = {n["type"]: n for n in s["nodes"]}
    assert {"LoadModel", "EncodePrompt", "Denoise", "DecodeVAE", "SaveImage"} <= set(by_type)
    assert by_type["Denoise"]["step"] == "denoise"
    assert by_type["Denoise"]["inputs"][0]["type"] == nodes.CONDITIONING
    assert by_type["SaveImage"]["terminal"]
    combo = by_type["LoadModel"]["widgets"][0]
    assert nodes.DEFAULT_MODEL in combo["options"] and "a/b" in combo["options"]


def test_compilation_en_demandes_de_generation():
    outputs = compile_workflow(Workflow.model_validate(basic(images=3)))
    out = outputs["5"]
    assert [r.seed for r in out.requests] == [3, 4, 5]
    r = out.requests[0]
    assert (r.prompt, r.width, r.height, r.steps) == ("un phare", 512, 768, 4)
    assert out.step_nodes == {StepKind.ENCODE: "2", StepKind.DENOISE: "3", StepKind.DECODE: "4"}


@pytest.mark.parametrize(("mutate", "node", "fragment"), [
    (lambda w: w["nodes"].pop("5"), None, "Enregistrer"),
    (lambda w: w["nodes"]["4"]["inputs"].clear(), "4", "non reliée"),
    (lambda w: w["nodes"]["2"]["widgets"].update(prompt="  "), "2", "vide"),
    (lambda w: w["nodes"]["3"]["widgets"].update(largeur=500), "3", "multiples de 16"),
    (lambda w: w["nodes"]["3"]["widgets"].update(etapes=0), "3", "minimum"),
    (lambda w: w["nodes"]["4"]["inputs"].update(latent={"node": "2", "output": "conditionnement"}),
     "4", "attend LATENT"),
    (lambda w: w["nodes"].update({"9": {"type": "Inconnu"}}), "9", "inconnu"),
])
def test_erreurs_signalees_sur_le_bon_noeud(mutate, node, fragment):
    wf = basic()
    mutate(wf)
    with pytest.raises(CompileError) as err:
        compile_workflow(Workflow.model_validate(wf))
    assert err.value.node == node
    assert fragment in str(err.value)


def test_boucle_detectee():
    # Les nœuds de base ne permettent pas de boucle (types) : nœud de test temporaire.
    nodes.node("_Relais", title="relais", category="test", terminal=True,
               inputs={"x": (nodes.LATENT, "x")}, outputs={"x": (nodes.LATENT, "x")})(
        lambda _id, x: {"x": x})
    try:
        wf = {"nodes": {
            "1": {"type": "_Relais", "inputs": {"x": {"node": "2", "output": "x"}}},
            "2": {"type": "_Relais", "inputs": {"x": {"node": "1", "output": "x"}}},
        }}
        with pytest.raises(CompileError, match="boucle"):
            compile_workflow(Workflow.model_validate(wf))
    finally:
        nodes.REGISTRY.pop("_Relais")


def test_execution_suivie_par_noeud_via_l_api(tmp_path):
    app = create_app(Coordinator(), workflows_dir=tmp_path)
    with TestClient(app) as client:
        reg = WorkerRegistration(name="pc", roles=list(StepKind), model=nodes.DEFAULT_MODEL)
        worker = Worker("", reg, FakeEngine(), lease_wait_s=0.2, client=client)
        worker.base = ""
        worker.register()

        r = client.post("/v1/runs", json=basic(images=2))
        assert r.status_code == 201, r.text
        run = r.json()
        assert run["state"] == "queued" and len(run["jobs"]) == 2

        for _ in range(6):
            assert worker.run_once()
        view = client.get(f"/v1/runs/{run['id']}").json()
        assert view["state"] == "done"
        assert view["nodes"]["3"]["workers"] == ["pc"]
        assert view["nodes"]["3"]["progress"] == 1.0
        assert view["nodes"]["5"]["done"] == 2 and len(view["nodes"]["5"]["images"]) == 2
        assert client.get(view["nodes"]["5"]["images"][0]).headers["content-type"] == "image/png"


def test_images_enregistrees_sur_disque_et_listees(tmp_path):
    out = tmp_path / "outputs"
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf", outputs_dir=out)
    with TestClient(app) as client:
        reg = WorkerRegistration(name="pc", roles=list(StepKind), model=nodes.DEFAULT_MODEL)
        worker = Worker("", reg, FakeEngine(), lease_wait_s=0.2, client=client)
        worker.base = ""
        worker.register()
        wf = basic(seed=7)
        wf["nodes"]["5"]["widgets"]["prefixe"] = "phare"
        run = client.post("/v1/runs", json=wf).json()
        for _ in range(3):
            worker.run_once()
        view = client.get(f"/v1/runs/{run['id']}").json()
        files = view["nodes"]["5"]["files"]
        assert len(files) == 1 and files[0].split("/")[-1].startswith("phare_")
        assert "_g7_" in files[0]
        saved = out / files[0]
        assert saved.is_file() and saved.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        listed = client.get("/v1/outputs").json()
        assert listed[0]["path"] == files[0]
        assert client.get(listed[0]["url"]).content == saved.read_bytes()


def test_prefixe_invalide_refuse(tmp_path):
    with TestClient(create_app(Coordinator(), workflows_dir=tmp_path)) as client:
        wf = basic()
        wf["nodes"]["5"]["widgets"]["prefixe"] = "../evil"
        r = client.post("/v1/runs", json=wf)
        assert r.status_code == 422 and r.json()["node"] == "5"


def test_erreur_de_compilation_renvoyee_avec_le_noeud(tmp_path):
    with TestClient(create_app(Coordinator(), workflows_dir=tmp_path)) as client:
        wf = basic(prompt="")
        r = client.post("/v1/runs", json=wf)
        assert r.status_code == 422
        assert r.json()["node"] == "2"


def test_progression_du_debruitage_visible_pendant_l_execution():
    c = Coordinator()
    c.register(WorkerRegistration(name="pc", roles=list(StepKind), model="m"))
    job = c.submit(GenerateRequest(prompt="p", model="m"))
    task = job.tasks[0]
    task.state, task.worker = "running", "pc"
    c.progress("pc", task.id, 0.5)
    assert c.view(job).tasks[0].progress == 0.5


def test_stockage_des_workflows(tmp_path):
    store = WorkflowStore(tmp_path)
    store.save("Mon été", {"graph": {"nodes": []}})
    assert store.list()[0]["name"] == "Mon été"
    assert store.load("Mon été") == {"graph": {"nodes": []}}
    for bad in ("../evil", "a/b", "", ".cache", "x" * 81):
        with pytest.raises(ValueError):
            store.save(bad, {})
    store.delete("Mon été")
    assert store.list() == []


def test_api_workflows_et_page_web(tmp_path):
    with TestClient(create_app(Coordinator(), workflows_dir=tmp_path)) as client:
        assert client.put("/v1/workflows/essai", json={"graph": {}}).status_code == 204
        assert client.get("/v1/workflows").json()[0]["name"] == "essai"
        assert client.get("/v1/workflows/essai").json() == {"graph": {}}
        assert client.get("/v1/workflows/absent").status_code == 404
        assert client.put("/v1/workflows/..%2Fevil", json={}).status_code in (400, 404)
        assert client.delete("/v1/workflows/essai").status_code == 204
        page = client.get("/")
        assert page.status_code == 200 and "litegraph.core.js" in page.text
        assert client.get("/ui/app.js").status_code == 200
        assert client.get("/ui/vendor/litegraph/litegraph.core.js").status_code == 200


def test_lora_choisi_par_defaut_quand_il_y_en_a():
    def lora_widget(dynamic):
        spec = next(n for n in nodes.schema(dynamic)["nodes"] if n["type"] == "LoRA")
        return spec["widgets"][0]

    w = lora_widget({"loras": ["a.safetensors", "b.safetensors"]})
    assert w["default"] == "a.safetensors"
    assert w["options"] == ["a.safetensors", "b.safetensors"]
    assert lora_widget({"loras": []})["options"] == [""]
    image = next(n for n in nodes.schema({"inputs": ["x.png"]})["nodes"]
                 if n["type"] == "LoadImage")["widgets"][0]
    assert image["default"] == ""  # image envoyée : pas de choix automatique


def test_arret_d_une_execution(tmp_path):
    with TestClient(create_app(Coordinator(), workflows_dir=tmp_path)) as client:
        r = client.post("/v1/runs", json=basic(images=3))
        assert r.status_code == 201, r.text
        run = r.json()
        assert run["state"] == "queued" and len(run["jobs"]) == 3
        view = client.post(f"/v1/runs/{run['id']}/cancel").json()
        assert view["state"] == "cancelled"
        assert view["nodes"]["5"]["state"] == "cancelled"
        assert client.get(f"/v1/runs/{run['id']}").json()["state"] == "cancelled"


class RefEngine(FakeEngine):
    """Faux moteur qui accepte des références et note leur taille."""

    def __init__(self):
        super().__init__()
        self.refs = []

    def denoise(self, embeds, *, images=None, loras=None, **kw):
        self.refs.append([im.size for im in images or []])
        return super().denoise(embeds, **kw)


def two_passes(images=2, save_first=False):
    """Passe 1 (basic) → son image en référence d'une passe 2."""
    wf = basic(images=images)
    if not save_first:
        wf["nodes"].pop("5")
    wf["nodes"].update({
        "6": {"type": "EncodePrompt", "widgets": {"prompt": "plus de détails"},
              "inputs": {"modele": {"node": "1", "output": "modele"}}},
        "7": {"type": "Denoise",
              "widgets": {"largeur": 512, "hauteur": 512, "etapes": 2, "guidage": 1.0,
                          "graine": 1, "images": 1, "taille_reference": True},
              "inputs": {"conditionnement": {"node": "6", "output": "conditionnement"},
                         "reference_1": {"node": "4", "output": "image"}}},
        "8": {"type": "DecodeVAE", "inputs": {"latent": {"node": "7", "output": "latent"}}},
        "9": {"type": "SaveImage", "widgets": {"prefixe": "passe2"},
              "inputs": {"image": {"node": "8", "output": "image"}}},
    })
    return wf


def test_schema_reference_accepte_une_image_produite():
    denoise = next(n for n in nodes.schema()["nodes"] if n["type"] == "Denoise")
    ref = next(p for p in denoise["inputs"] if p["name"] == "reference_1")
    assert ref["type"] == "REFERENCE,IMAGE"


@pytest.mark.parametrize("save_first", [False, True])
def test_passes_successives(tmp_path, save_first):
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf",
                     inputs_dir=tmp_path / "inputs")
    with TestClient(app) as client:
        reg = WorkerRegistration(name="pc", roles=list(StepKind), model=nodes.DEFAULT_MODEL)
        engine = RefEngine()
        worker = Worker("", reg, engine, lease_wait_s=0.2, client=client)
        worker.base = ""
        worker.register()

        r = client.post("/v1/runs", json=two_passes(images=2, save_first=save_first))
        assert r.status_code == 201, r.text
        run = r.json()
        # Image après image, de bout en bout : la 2e image de passe 1 attend que la
        # 1re soit allée au bout de la passe 2.
        assert len(run["jobs"]) == 1
        assert run["nodes"]["9"]["state"] == "queued"
        assert run["nodes"]["9"]["total"] == 2

        while worker.run_once():
            pass
        view = client.get(f"/v1/runs/{run['id']}").json()
        assert view["state"] == "done", view
        assert len(view["jobs"]) == 4  # 2 images de passe 1, chacune reprise en passe 2
        assert view["nodes"]["9"]["done"] == 2 and len(view["nodes"]["9"]["images"]) == 2
        assert view["nodes"]["7"]["done"] == 2
        if save_first:
            assert view["nodes"]["5"]["done"] == 2  # image de passe 1 produite une fois
        else:
            assert "5" not in view["nodes"]
        # Passe 2 : l'image de passe 1 (8×8) en référence, taille calée dessus.
        assert engine.refs == [[], [(8, 8)], [], [(8, 8)]]
        jobs = [client.get(f"/v1/jobs/{j}").json() for j in view["jobs"]]
        second = [j for j in jobs if j["request"]["prompt"] == "plus de détails"]
        assert [(j["request"]["width"], j["request"]["height"]) for j in second] == \
            [(256, 256)] * 2
        assert all(len(j["request"]["images"]) == 1 for j in second)


def test_passe_suivante_annulee_avec_l_execution(tmp_path):
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf",
                     inputs_dir=tmp_path / "inputs")
    with TestClient(app) as client:
        run = client.post("/v1/runs", json=two_passes(images=1)).json()
        view = client.post(f"/v1/runs/{run['id']}/cancel").json()
        assert view["state"] == "cancelled" and len(view["jobs"]) == 1

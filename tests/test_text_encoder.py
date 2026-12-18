"""Choix manuel de l'encodeur de texte : catalogue, nœud « Modèle », coordinateur,
worker, moteur, métadonnées et outils MCP."""

import io
import json

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from safetensors.torch import load_file, save_file
from test_catalog import _flux2_bfl, _qwen3
from test_distributed import ALL, MODEL, FakeEngine
from test_flux3 import _flux3, _qwen
from test_workflow import basic

from fresque import catalog, nodes
from fresque.coordinator import Coordinator, create_app
from fresque.pipelines import flux2_klein
from fresque.pipelines.sources import FilesSource
from fresque.protocol import GenerateRequest, StepKind, WorkerRegistration, uses_text_encoder
from fresque.worker import Worker
from fresque.workflow import CompileError, Workflow, compile_workflow


def _fp8(path):
    """Même encodeur, une couche en FP8 (comme les fichiers « fp8mixed » de ComfyUI)."""
    t = load_file(path)
    key = next(k for k in t if k.endswith("q_proj.weight"))
    t[key] = t[key].to(torch.float8_e4m3fn)
    save_file(t, path)


@pytest.fixture
def models(tmp_path):
    for sub in ("diffusion_models", "text_encoders", "vae"):
        (tmp_path / sub).mkdir()
    _flux2_bfl(tmp_path / "diffusion_models" / "klein.safetensors", txt=96)
    _qwen3(tmp_path / "text_encoders" / "qwen-bf16.safetensors", hidden=32)
    _qwen3(tmp_path / "text_encoders" / "qwen-fp8.safetensors", hidden=32)
    _fp8(tmp_path / "text_encoders" / "qwen-fp8.safetensors")
    _qwen3(tmp_path / "text_encoders" / "qwen-grand.safetensors", hidden=48)  # incompatible
    return tmp_path


# --- Catalogue et sources ----------------------------------------------------------------


def test_encodeurs_compatibles_du_plus_fidele_au_moins_fidele(models):
    entry = catalog.scan([models]).find("klein")
    assert entry.text_encoder_names() == ["qwen-bf16", "qwen-fp8"]  # pas qwen-grand
    assert entry.text_encoder.name == "qwen-bf16"  # choix automatique : non quantifié
    assert "au choix aussi : qwen-fp8" in entry.describe()
    assert entry.with_text_encoder("qwen-fp8").text_encoder.name == "qwen-fp8"
    assert entry.with_text_encoder(None) is entry
    assert entry.with_text_encoder(catalog.AUTO_TEXT_ENCODER) is entry
    with pytest.raises(catalog.TextEncoderError, match="Qwen3 de taille 32 attendu"):
        entry.with_text_encoder("qwen-grand")


def test_flux3_ne_propose_que_qwen3_vl(models):
    _flux3(models / "diffusion_models" / "f3.safetensors")
    _qwen(models / "text_encoders" / "vl-a.safetensors", hidden=32)
    _qwen(models / "text_encoders" / "vl-b.safetensors", hidden=32)
    _qwen(models / "text_encoders" / "texte.safetensors", hidden=32, vision=False)
    entry = catalog.scan([models]).find("f3")
    assert entry.text_encoder_names() == ["vl-a", "vl-b"]
    with pytest.raises(catalog.TextEncoderError, match="Qwen3-VL"):
        entry.with_text_encoder("texte")


def test_source_avec_un_autre_encodeur_et_fichier_depose_ensuite(models):
    src = FilesSource(catalog.scan([models]).find("klein"), models, [models])
    fp8 = src.with_text_encoder("qwen-fp8")
    assert fp8.text_encoder_name == "qwen-fp8" and src.text_encoder_name == "qwen-bf16"
    assert fp8.ids("text_encoder")[0] == "qwen-fp8"  # clés des caches propres à l'encodeur
    assert fp8.with_text_encoder(None).text_encoder_name == "qwen-bf16"
    # Déposé après le chargement du modèle : trouvé en relisant les dossiers.
    _qwen3(models / "text_encoders" / "qwen-nouveau.safetensors", hidden=32)
    assert src.with_text_encoder("qwen-nouveau").text_encoder_name == "qwen-nouveau"


# --- Moteur : encodeur remplacé sans toucher au transformer ---------------------------------


def _engine(models, monkeypatch, strategy="cpu"):
    loads = []

    def load(self, component):
        loads.append((component, self.text_encoder_name))
        return torch.nn.Linear(2, 2)

    monkeypatch.setattr(FilesSource, "load", load)
    monkeypatch.setattr(FilesSource, "sizes_mib", lambda self: {"text_encoder": 10})
    engine = flux2_klein.Flux2Klein.__new__(flux2_klein.Flux2Klein)
    engine.source = FilesSource(catalog.scan([models]).find("klein"), models, [models])
    engine.components = flux2_klein.COMPONENTS
    engine.strategy, engine.formats = strategy, {"text_encoder": "bf16"}
    engine.text_encoder_on_cpu, engine.residency, engine.quant_cache_dir = False, None, None
    engine.sizes_mib = {"text_encoder": 10}
    transformer = torch.nn.Linear(2, 2)
    engine.pipe = type("P", (), {"text_encoder": torch.nn.Linear(2, 2),
                                 "transformer": transformer})()
    model, revision = engine.source.ids("text_encoder")
    engine._model_tag = {"model": model, "revision": revision, "text_encoder_format": "bf16"}
    return engine, loads, transformer


def test_moteur_change_d_encodeur_sans_recharger_le_transformer(models, monkeypatch):
    engine, loads, transformer = _engine(models, monkeypatch)
    assert engine.text_encoder_name == "qwen-bf16"
    assert not engine.set_text_encoder(None) and not engine.set_text_encoder("qwen-bf16")
    assert loads == []  # déjà celui-là
    assert engine.set_text_encoder("qwen-fp8")
    assert loads == [("text_encoder", "qwen-fp8")]
    assert engine.pipe.transformer is transformer  # transformer intact
    assert engine.text_encoder_name == "qwen-fp8"
    assert engine._model_tag["model"] == "qwen-fp8"  # embeddings en cache par encodeur
    assert engine.set_text_encoder(None) and engine.text_encoder_name == "qwen-bf16"
    with pytest.raises(catalog.TextEncoderError):
        engine.set_text_encoder("qwen-grand")
    assert engine.text_encoder_name == "qwen-bf16"  # refusé : rien n'a changé


def test_moteur_sequential_demande_un_rechargement_complet(models, monkeypatch):
    engine, _, _ = _engine(models, monkeypatch, strategy="sequential")
    with pytest.raises(NotImplementedError):
        engine.set_text_encoder("qwen-fp8")


# --- Nœud « Modèle » et compilation ------------------------------------------------------


def test_noeud_modele_propose_les_encodeurs_du_modele_choisi():
    s = nodes.schema({"models": ["klein"], "text_encoders": ["a", "b", "c"]},
                     {"text_encoders": {"klein": ["a", "b"], "autre": ["c"]}})
    spec = next(n for n in s["nodes"] if n["type"] == "LoadModel")
    widget = next(w for w in spec["widgets"] if w["name"] == "encodeur")
    assert widget["default"] == "automatique" and widget["options"][0] == "automatique"
    assert widget["options_by"] == "modele" and widget["choices"] == "text_encoders"
    assert s["choices"]["text_encoders"]["klein"] == ["a", "b"]


def test_encodeur_choisi_passe_dans_la_demande_et_ancien_workflow_automatique():
    wf = basic()
    assert compile_workflow(Workflow.model_validate(wf))["5"].requests[0].text_encoder is None
    wf["nodes"]["1"]["widgets"]["encodeur"] = "automatique"
    assert compile_workflow(Workflow.model_validate(wf))["5"].requests[0].text_encoder is None
    wf["nodes"]["1"]["widgets"]["encodeur"] = "qwen-fp8"
    wf["nodes"]["1a"] = {"type": "LoRA", "widgets": {"lora": "style", "force": 0.5},
                         "inputs": {"modele": {"node": "1", "output": "modele"}}}
    wf["nodes"]["2"]["inputs"]["modele"] = {"node": "1a", "output": "modele"}
    r = compile_workflow(Workflow.model_validate(wf))["5"].requests[0]
    assert r.text_encoder == "qwen-fp8" and r.loras[0].name == "style"  # suit les LoRA


def test_encodeur_incompatible_refuse_sur_le_noeud_modele():
    wf = basic()
    wf["nodes"]["1"]["widgets"]["encodeur"] = "qwen-grand"
    token = nodes.TEXT_ENCODERS.set({nodes.DEFAULT_MODEL: ["qwen-bf16", "qwen-fp8"]})
    try:
        with pytest.raises(CompileError) as err:
            compile_workflow(Workflow.model_validate(wf))
    finally:
        nodes.TEXT_ENCODERS.reset(token)
    assert err.value.node == "1"
    assert "qwen-grand" in str(err.value) and "qwen-fp8" in str(err.value)


def test_etapes_qui_encodent_un_prompt():
    plain = GenerateRequest(prompt="x")
    assert uses_text_encoder(plain, StepKind.ENCODE)
    assert not uses_text_encoder(plain, StepKind.DENOISE)
    assert not uses_text_encoder(plain, StepKind.DECODE)
    assert uses_text_encoder(plain, StepKind.FACE)
    assert GenerateRequest(prompt="x", text_encoder="automatique").text_encoder is None


# --- Coordinateur et worker ----------------------------------------------------------------


class SwitchingEngine(FakeEngine):
    """Moteur factice qui sait changer d'encodeur."""

    def __init__(self, name="auto"):
        super().__init__()
        self.text_encoder_name = name
        self.switches = []

    def set_text_encoder(self, name):
        if name == "qwen-grand":
            raise catalog.TextEncoderError("encodeur « qwen-grand » incompatible")
        self.switches.append(name)
        self.text_encoder_name = name or "qwen-bf16"
        return True


ENCODERS = {MODEL: ["qwen-bf16", "qwen-fp8"], "klein-9b": ["qwen8"]}


def _worker(client, engine, factory=None, name="pc"):
    reg = WorkerRegistration(name=name, roles=ALL, model=MODEL)
    w = Worker("", reg, engine, lease_wait_s=0.2, client=client, engine_factory=factory,
               models_provider=lambda: ENCODERS)
    w.base = ""
    w.register()
    return w


def test_encodeurs_annonces_et_encodeur_inconnu_refuse_a_la_demande():
    with TestClient(create_app(Coordinator())) as client:
        _worker(client, SwitchingEngine())
        assert client.get("/v1/workers").json()[0]["text_encoders"] == ENCODERS
        s = client.get("/v1/nodes").json()
        assert s["choices"]["text_encoders"][MODEL] == ["qwen-bf16", "qwen-fp8"]
        r = client.post("/v1/jobs", json={"prompt": "x", "text_encoder": "qwen8"})
        assert r.status_code == 422 and "qwen-fp8" in r.json()["detail"]
        # Workflow de l'éditeur : refusé sur le nœud « Modèle ».
        wf = basic()
        wf["nodes"]["1"]["widgets"]["encodeur"] = "qwen8"
        r = client.post("/v1/runs", json=wf)
        assert r.status_code == 422 and r.json()["node"] == "1"


def test_worker_change_d_encodeur_seul_et_l_inscrit_dans_l_image():
    engine = SwitchingEngine()
    with TestClient(create_app(Coordinator())) as client:
        w = _worker(client, engine)
        job = client.post("/v1/jobs", json={"prompt": "x", "text_encoder": "qwen-fp8"}).json()
        while w.run_once():
            pass
        assert engine.switches == ["qwen-fp8"]  # à l'encodage seulement, une fois
        assert w.engine is engine  # le modèle n'a pas été rechargé
        view = client.get(f"/v1/jobs/{job['id']}").json()
        assert view["state"] == "done" and view["request"]["text_encoder"] == "qwen-fp8"
        info = json.loads(Image.open(io.BytesIO(client.get(view["image_url"]).content))
                          .info["fresque"])
        assert info["text_encoder"] == "qwen-fp8" and info["text_encoder_file"] == "qwen-fp8"
        # Même encodeur : rien à recharger ; automatique : retour au choix du catalogue.
        client.post("/v1/jobs", json={"prompt": "y", "text_encoder": "qwen-fp8"})
        client.post("/v1/jobs", json={"prompt": "z"})
        while w.run_once():
            pass
        assert engine.switches == ["qwen-fp8", None]


def test_autre_modele_charge_directement_avec_l_encodeur_demande():
    loaded = []

    def factory(model, text_encoder=None):
        loaded.append((model, text_encoder))
        return SwitchingEngine(text_encoder or "auto")

    with TestClient(create_app(Coordinator())) as client:
        w = _worker(client, SwitchingEngine(), factory)
        client.post("/v1/jobs", json={"prompt": "x", "model": "klein-9b", "text_encoder": "qwen8"})
        while w.run_once():
            pass
        assert loaded == [("klein-9b", "qwen8")]  # un seul chargement, déjà le bon encodeur
        assert w.engine.switches == []


def test_encodeur_refuse_par_le_worker_sans_nouvel_essai():
    with TestClient(create_app(Coordinator())) as client:
        reg = WorkerRegistration(name="vieux", roles=ALL, model=MODEL)  # n'annonce rien
        w = Worker("", reg, SwitchingEngine(), lease_wait_s=0.2, client=client)
        w.base = ""
        w.register()
        job = client.post("/v1/jobs", json={"prompt": "x", "text_encoder": "qwen-grand"}).json()
        assert w.run_once()
        view = client.get(f"/v1/jobs/{job['id']}").json()
        assert view["state"] == "failed" and "qwen-grand" in view["error"]


def test_encodage_confie_a_la_machine_qui_a_l_encodeur():
    coord = Coordinator()
    with TestClient(create_app(coord)) as client:
        sans = _worker(client, SwitchingEngine(), name="sans")
        coord.workers["sans"].reg.text_encoders = {MODEL: ["qwen-bf16"]}
        avec = _worker(client, SwitchingEngine(), name="avec")
        job = client.post("/v1/jobs", json={"prompt": "x", "text_encoder": "qwen-fp8"}).json()
        assert not sans.run_once()  # rien pour elle : il lui manque l'encodeur
        assert avec.run_once()
        view = client.get(f"/v1/jobs/{job['id']}").json()
        assert view["tasks"][0]["worker"] == "avec"

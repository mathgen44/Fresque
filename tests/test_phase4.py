"""Phase 4 et suivi en direct : composition, essayage, analyse des visages, aperçus."""

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_distributed import MODEL, CpuEncoderEngine, FakeEngine
from test_references import png
from test_workflow import basic

from fresque import faces
from fresque.coordinator import Coordinator, create_app
from fresque.protocol import GenerateRequest, State, StepKind, WorkerRegistration
from fresque.worker import Worker

ALL4 = [StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE, StepKind.ANALYZE]


class FakeAnalyzer:
    def __init__(self):
        self.calls = []

    def analyze(self, image, reference=None):
        self.calls.append((image[:4], reference is not None))
        return {"faces": [{"box": [1, 2, 3, 4], "confidence": 0.9, "similarity": 0.5}],
                "threshold": faces.SAME_PERSON, "reference_faces": 1,
                "similarity": 0.5, "same_person": True}


def _app(tmp_path):
    return create_app(Coordinator(), workflows_dir=tmp_path / "wf", inputs_dir=tmp_path / "in",
                      outputs_dir=tmp_path / "out")


def _worker(client, name="pc", roles=ALL4, engine=None, analyzer=None):
    reg = WorkerRegistration(name=name, roles=roles, model=MODEL, host="pc")
    w = Worker("", reg, engine or FakeEngine(), lease_wait_s=0.2, client=client,
               analyzer_factory=lambda: analyzer or FakeAnalyzer())
    w.base = ""
    w.register()
    return w


def _with_faces(image_id=None):
    wf = basic()
    wf["nodes"]["6"] = {"type": "FaceAnalyze",
                        "inputs": {"image": {"node": "4", "output": "image"}}}
    wf["nodes"]["5"]["inputs"]["image"] = {"node": "6", "output": "image"}
    if image_id:
        wf["nodes"]["7"] = {"type": "LoadImage", "widgets": {"image": image_id}}
        wf["nodes"]["6"]["inputs"]["reference"] = {"node": "7", "output": "image"}
    return wf


# --- Analyse des visages ------------------------------------------------------------------


def test_analyse_des_visages_quatrieme_etape(tmp_path):
    analyzer = FakeAnalyzer()
    with TestClient(_app(tmp_path)) as client:
        ref = client.post("/v1/uploads?name=moi.png", content=png()).json()["id"]
        w = _worker(client, analyzer=analyzer)
        run = client.post("/v1/runs", json=_with_faces(ref)).json()
        job = client.get(f"/v1/jobs/{run['jobs'][0]}").json()
        assert job["request"]["analyze_faces"] and job["request"]["face_reference"] == ref
        assert [t["kind"] for t in job["tasks"]] == ["encode", "denoise", "decode", "analyze"]
        for _ in range(4):
            assert w.run_once()
        job = client.get(f"/v1/jobs/{run['jobs'][0]}").json()
        assert job["state"] == "done" and job["analysis"]["same_person"]
        assert job["file"]  # image enregistrée dès le décodage
        assert client.get(job["image_url"]).content[:4] == b"\x89PNG"
        assert analyzer.calls == [(b"\x89PNG", True)]  # PNG produit + référence
        view = client.get(f"/v1/runs/{run['id']}").json()
        assert view["state"] == "done"
        assert view["nodes"]["6"]["analyses"][0]["similarity"] == 0.5
        assert view["nodes"]["6"]["done"] == 1


def test_analyse_sans_reference_et_sans_modele(tmp_path):
    """L'analyse ne dépend pas du modèle : un worker sans ce modèle peut s'en charger."""
    with TestClient(_app(tmp_path)) as client:
        gpu = _worker(client, "gpu", roles=[StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE])
        cpu = _worker(client, "cpu", roles=[StepKind.ANALYZE])
        cpu.reg.model = "autre-modele"
        cpu.register()
        run = client.post("/v1/runs", json=_with_faces()).json()
        for _ in range(3):
            assert gpu.run_once()
        assert cpu.run_once()
        job = client.get(f"/v1/jobs/{run['jobs'][0]}").json()
        assert job["state"] == "done"
        assert [t["worker"] for t in job["tasks"]] == ["gpu", "gpu", "gpu", "cpu"]
        assert job["request"]["face_reference"] is None


def test_la_voie_d_encodage_prend_aussi_l_analyse():
    with TestClient(create_app(Coordinator())) as client:
        reg = WorkerRegistration(name="pc", roles=ALL4, model=MODEL, host="pc")
        main = Worker("", reg, CpuEncoderEngine(), client=client)
        lane = main.encoder_lane(client=client)
        assert lane.reg.roles == [StepKind.ENCODE, StepKind.ANALYZE]
        assert main.reg.roles == [StepKind.DENOISE, StepKind.DECODE]


def test_une_seule_analyse_par_image():
    from fresque.workflow import CompileError, Workflow, compile_workflow

    wf = _with_faces()
    wf["nodes"]["8"] = {"type": "FaceAnalyze",
                        "inputs": {"image": {"node": "6", "output": "image"}}}
    wf["nodes"]["5"]["inputs"]["image"] = {"node": "8", "output": "image"}
    with pytest.raises(CompileError, match="déjà analysée"):
        compile_workflow(Workflow.model_validate(wf))


MODELS_DIR = Path(__file__).resolve().parents[1] / "models" / "faces"


@pytest.mark.skipif(not (MODELS_DIR / faces.MODELS["recognizer"][0]).is_file(),
                    reason="modèles de visages absents")
def test_analyseur_reel_sans_visage():
    pytest.importorskip("cv2")
    result = faces.FaceAnalyzer(MODELS_DIR).analyze(png(320, 240), png(320, 240))
    assert result["faces"] == [] and result["similarity"] is None
    assert result["reference_faces"] == 0


def test_modele_de_visage_altere_rejete(tmp_path):
    for name, _, _ in faces.MODELS.values():
        (tmp_path / name).write_bytes(b"pas le bon fichier")
    with pytest.raises(RuntimeError, match="empreinte"):
        faces.ensure_models(tmp_path)


# --- Composition multi-sujets et essayage ---------------------------------------------------


def _conditioning_workflow(node: dict, refs: dict[str, str]):
    wf = basic()
    wf["nodes"]["2"] = node
    node["inputs"]["modele"] = {"node": "1", "output": "modele"}
    for i, (port, image_id) in enumerate(refs.items()):
        wf["nodes"][f"r{i}"] = {"type": "LoadImage", "widgets": {"image": image_id}}
        node["inputs"][port] = {"node": f"r{i}", "output": "image"}
    return wf


def test_composition_multi_sujets(tmp_path):
    with TestClient(_app(tmp_path)) as client:
        a = client.post("/v1/uploads?name=chien.png", content=png(color=(1, 2, 3))).json()["id"]
        b = client.post("/v1/uploads?name=chat.png", content=png(color=(4, 5, 6))).json()["id"]
        wf = _conditioning_workflow(
            {"type": "Composition", "inputs": {},
             "widgets": {"scene": "sur un canapé", "description_1": "le chien",
                         "description_2": "le chat"}},
            {"sujet_1": a, "sujet_2": b})
        run = client.post("/v1/runs", json=wf).json()
        req = client.get(f"/v1/jobs/{run['jobs'][0]}").json()["request"]
        assert req["images"] == [a, b]
        assert "image 1: le chien" in req["prompt"] and "image 2: le chat" in req["prompt"]
        assert req["prompt"].startswith("sur un canapé.")


def test_essayage_virtuel_et_references_en_plus(tmp_path):
    with TestClient(_app(tmp_path)) as client:
        ids = [client.post(f"/v1/uploads?name=i{i}.png", content=png(64 + i, 48)).json()["id"]
               for i in range(4)]
        wf = _conditioning_workflow(
            {"type": "TryOn", "inputs": {},
             "widgets": {"article": "the red coat", "consignes": "studio light"}},
            {"personne": ids[0], "vetement": ids[1]})
        wf["nodes"]["9"] = {"type": "LoadImage", "widgets": {"image": ids[2]}}
        wf["nodes"]["3"]["inputs"]["reference_1"] = {"node": "9", "output": "image"}
        run = client.post("/v1/runs", json=wf).json()
        req = client.get(f"/v1/jobs/{run['jobs'][0]}").json()["request"]
        # Personne, vêtement, puis les références du débruitage ; cadrage de la personne.
        assert req["images"] == ids[:3]
        assert req["width"] == req["height"] == 256  # 64×48 : minimum de 256
        assert "image 1" in req["prompt"] and "the red coat from image 2" in req["prompt"]
        assert req["prompt"].endswith("studio light")
        # Au-delà de 4 images en tout : refusé.
        for i in (2, 3):
            wf["nodes"][f"x{i}"] = {"type": "LoadImage", "widgets": {"image": ids[3]}}
            wf["nodes"]["3"]["inputs"][f"reference_{i}"] = {"node": f"x{i}", "output": "image"}
        r = client.post("/v1/runs", json=wf)
        assert r.status_code == 422 and "au plus 4" in r.json()["detail"]


# --- Suivi en direct : aperçu du débruitage --------------------------------------------------


def test_apercu_transmis_puis_efface():
    async def scenario():
        c = Coordinator()
        c.register(WorkerRegistration(name="pc", roles=ALL4, model=MODEL))
        job = c.submit(GenerateRequest(prompt="p"))
        enc = await c.lease("pc", 0.05)
        c.complete("pc", enc.id, b"E", 0.1)
        den = await c.lease("pc", 0.05)
        c.progress("pc", den.id, 0.5, b"\xff\xd8jpeg")
        view = c.view(job)
        assert view.tasks[1].preview_url.endswith(f"/tasks/{den.id}/preview?n=1")
        assert c.preview(den.id) == b"\xff\xd8jpeg"
        c.progress("pc", den.id, 0.75)  # sans aperçu : le précédent reste
        assert c.view(job).tasks[1].preview_url.endswith("?n=1")
        c.complete("pc", den.id, b"L", 0.1)
        assert c.view(job).tasks[1].preview_url is None
        assert job.state == State.RUNNING
    asyncio.run(scenario())


def test_apercu_dans_le_noeud_debruitage_via_http(tmp_path):
    class PreviewEngine(FakeEngine):
        def denoise(self, embeds, *, progress=None, **kw):
            # Le suivi pendant le débruitage voit l'aperçu dans le nœud Débruitage ;
            # « Enregistrer l'image » n'affiche que l'image enregistrée.
            progress(0.5, b"\xff\xd8preview")
            view = client.get(f"/v1/runs/{run['id']}").json()
            seen.append((view, client.get(view["nodes"]["3"]["preview"]).content))
            return super().denoise(embeds, **kw)

    seen = []
    with TestClient(_app(tmp_path)) as client:
        w = _worker(client, engine=PreviewEngine())
        run = client.post("/v1/runs", json=basic()).json()
        for _ in range(3):
            assert w.run_once()
        view, preview = seen[0]
        assert view["nodes"]["3"]["state"] == "running" and view["nodes"]["3"]["progress"] == 0.5
        assert preview == b"\xff\xd8preview" and view["nodes"]["5"]["preview"] is None
        after = client.get(f"/v1/runs/{run['id']}").json()["nodes"]
        assert after["3"]["preview"] is None
        assert after["5"]["preview"] is None and after["5"]["images"]


def test_apercu_des_latents():
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from io import BytesIO

    from PIL import Image

    from fresque.pipelines.flux2_klein import latent_preview

    data = latent_preview(torch.zeros(1, 32 * 48, 128), width=768, height=512)
    img = Image.open(BytesIO(data))
    assert img.format == "JPEG" and img.size == (256, 171)


def test_references_reduites_selon_la_vram_libre():
    pytest.importorskip("diffusers")
    from fresque.pipelines.flux2_klein import MIN_REFERENCE_PIXELS, fit_references

    gib = 2**30
    sizes = [(832, 1216), (2048, 2048)]
    kw = {"width": 832, "height": 1216, "inner_dim": 4096}
    # Place suffisante : tailles du pipeline (plafond 1 Mpx), inchangées sinon.
    assert fit_references(sizes, available_bytes=12 * gib, **kw) == [(832, 1216), (1024, 1024)]
    # Klein 9B, ~6 Go libres : réduites ensemble, proportions gardées, multiples de 16.
    fitted = fit_references(sizes, available_bytes=6 * gib, **kw)
    assert all(w % 16 == 0 and h % 16 == 0 for w, h in fitted)
    assert 0.4 < fitted[0][0] * fitted[0][1] / 2**20 < 0.8
    assert abs(fitted[0][0] / fitted[0][1] - 832 / 1216) < 0.03
    # Presque rien de libre : plancher de lisibilité.
    tiny = fit_references(sizes, available_bytes=1 * gib, **kw)
    assert all(w * h >= MIN_REFERENCE_PIXELS * 0.9 for w, h in tiny)
    # Transformer en NF4 : ~35 % de VRAM en moins par jeton, références moins réduites.
    nf4 = fit_references(sizes, available_bytes=6 * gib, transformer_format="nf4", **kw)
    assert nf4[0][0] * nf4[0][1] > fitted[0][0] * fitted[0][1] * 1.3
    assert fit_references(sizes, available_bytes=6 * gib, transformer_format="fp8dyn",
                          **kw) == fitted


def test_essayage_avec_vetement_seulement_decrit(tmp_path):
    with TestClient(_app(tmp_path)) as client:
        person = client.post("/v1/uploads?name=p.png", content=png(64, 48)).json()["id"]
        hat = client.post("/v1/uploads?name=h.png", content=png(32, 32)).json()["id"]
        wf = _conditioning_workflow(
            {"type": "TryOn", "inputs": {},
             "widgets": {"article": "a white linen shirt", "article_2": "the hat"}},
            {"personne": person, "vetement_2": hat})
        run = client.post("/v1/runs", json=wf).json()
        req = client.get(f"/v1/jobs/{run['jobs'][0]}").json()["request"]
        assert req["images"] == [person, hat]
        assert "wearing a white linen shirt and the hat from image 2" in req["prompt"]
        # Ni image ni description : rien à essayer.
        wf["nodes"]["2"]["widgets"].update(article="", article_2="")
        wf["nodes"]["2"]["inputs"].pop("vetement_2")
        r = client.post("/v1/runs", json=wf)
        assert r.status_code == 422 and "décrire le vêtement" in r.json()["detail"]

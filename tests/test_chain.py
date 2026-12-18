"""Débruitages chaînés : aperçus, plusieurs images produites en références, Format
d'image — sans GPU."""

import pytest
from fastapi.testclient import TestClient
from test_workflow import RefEngine

from fresque import nodes
from fresque.coordinator import Coordinator, create_app
from fresque.protocol import StepKind, WorkerRegistration
from fresque.worker import Worker
from fresque.workflow import CompileError, Runs, Workflow, compile_workflow

OTHER_MODEL = "black-forest-labs/FLUX.2-klein-9B"


def generation(prefix: str, prompt: str, model: str, *, images=1, seed=1, lora=None):
    """Une génération complète (modèle, LoRA facultatif, prompt, débruitage, VAE), sans
    enregistrement : nœuds `<prefix>1` à `<prefix>5`."""
    p = prefix
    out = {
        f"{p}1": {"type": "LoadModel", "widgets": {"modele": model}},
        f"{p}3": {"type": "EncodePrompt", "widgets": {"prompt": prompt},
                  "inputs": {"modele": {"node": f"{p}2" if lora else f"{p}1",
                                        "output": "modele"}}},
        f"{p}4": {"type": "Denoise",
                  "widgets": {"largeur": 512, "hauteur": 512, "etapes": 2, "graine": seed,
                              "images": images},
                  "inputs": {"conditionnement": {"node": f"{p}3",
                                                 "output": "conditionnement"}}},
        f"{p}5": {"type": "DecodeVAE",
                  "inputs": {"latent": {"node": f"{p}4", "output": "latent"}}},
    }
    if lora:
        out[f"{p}2"] = {"type": "LoRA", "widgets": {"lora": lora, "force": 0.8},
                        "inputs": {"modele": {"node": f"{p}1", "output": "modele"}}}
    return out


def assembled(images=1, previews=True, fmt="16:9 horizontal"):
    """Deux générations différentes (modèles et LoRA différents), assemblées par un
    troisième débruitage qui les reçoit en références ; aperçus des deux premières, et
    taille du troisième donnée par un Format d'image."""
    wf = {**generation("a", "un chat roux", nodes.DEFAULT_MODEL, images=images, seed=1),
          **generation("b", "un chapeau bleu", OTHER_MODEL, images=images, seed=2,
                       lora="style.safetensors"),
          **generation("c", "le chat de l'image 1 porte le chapeau de l'image 2",
                       OTHER_MODEL, seed=3)}
    wf["c4"]["inputs"].update({
        "reference_1": {"node": "a5", "output": "image"},
        "reference_2": {"node": "b5", "output": "image"},
        "largeur": {"node": "f", "output": "largeur"},
        "hauteur": {"node": "f", "output": "hauteur"}})
    wf["f"] = {"type": "ImageFormat", "widgets": {"format": fmt,
                                                  "taille": nodes.FORMAT_SIZES[0]}}
    wf["save"] = {"type": "SaveImage", "widgets": {"prefixe": "assemblage"},
                  "inputs": {"image": {"node": "c5", "output": "image"}}}
    if previews:
        wf["pa"] = {"type": "PreviewImage", "inputs": {"image": {"node": "a5",
                                                                 "output": "image"}}}
        wf["pb"] = {"type": "PreviewImage", "inputs": {"image": {"node": "b5",
                                                                 "output": "image"}}}
    return {"nodes": wf}


# --- Format d'image ------------------------------------------------------------------


@pytest.mark.parametrize("size", nodes.FORMAT_SIZES)
@pytest.mark.parametrize("name", nodes.FORMATS)
def test_formats_multiples_de_16_aux_bonnes_proportions(name, size):
    w, h = nodes.image_format(name, size)
    assert w % 16 == 0 and h % 16 == 0 and 256 <= min(w, h) and max(w, h) <= 2048
    ratio, orientation = name.split(" ")
    a, b = (int(x) for x in ratio.split(":"))
    assert abs(w / h - a / b) / (a / b) < 0.02
    assert (w >= h) if orientation == "horizontal" else (w <= h) if orientation == \
        "vertical" else w == h
    target = {0: 1.0, 1: 0.5, 2: 2.0}[nodes.FORMAT_SIZES.index(size)] * 1024 ** 2
    assert 0.8 < w * h / target < 1.25


def test_formats_usuels_proposes():
    for name in ("1:1 carré", "4:3 horizontal", "3:4 vertical", "3:2 horizontal",
                 "2:3 vertical", "16:9 horizontal", "9:16 vertical", "21:9 horizontal",
                 "9:21 vertical"):
        assert name in nodes.FORMATS
    assert nodes.image_format("16:9 horizontal", nodes.FORMAT_SIZES[0]) == (1360, 768)
    assert nodes.image_format("9:16 vertical", nodes.FORMAT_SIZES[0]) == (768, 1360)


def test_schema_format_et_entrees_largeur_hauteur():
    s = nodes.schema()
    by_type = {n["type"]: n for n in s["nodes"]}
    assert [o["type"] for o in by_type["ImageFormat"]["outputs"]] == [nodes.INT, nodes.INT]
    denoise = {p["name"]: p for p in by_type["Denoise"]["inputs"]}
    assert denoise["largeur"]["type"] == nodes.INT and denoise["largeur"]["optional"]
    assert s["formats"]["16:9 horizontal|" + nodes.FORMAT_SIZES[0]] == [1360, 768]
    preview = by_type["PreviewImage"]
    assert preview["terminal"] and preview["preview"]
    assert preview["outputs"][0]["type"] == nodes.IMAGE


def test_format_relie_l_emporte_sur_la_taille_de_la_reference():
    outputs, *_ = Runs._stages(compile_workflow(Workflow.model_validate(assembled())))
    (req,) = outputs["save"].requests
    assert (req.width, req.height) == (1360, 768)
    # Sans Format relié : la taille de la première référence (taille_reference).
    wf = assembled()
    for name in ("largeur", "hauteur"):
        wf["nodes"]["c4"]["inputs"].pop(name)
    outputs, *_ = Runs._stages(compile_workflow(Workflow.model_validate(wf)))
    assert outputs["save"].fit_source


def test_largeur_reliee_validee_comme_le_widget():
    wf = assembled()
    wf["nodes"]["n"] = {"type": "ImageFormat", "widgets": {"format": "1:1 carré",
                                                           "taille": nodes.FORMAT_SIZES[0]}}
    wf["nodes"]["c4"]["inputs"]["largeur"] = {"node": "n", "output": "largeur"}
    outputs = compile_workflow(Workflow.model_validate(wf))
    assert (outputs["save"].requests[0].width, outputs["save"].requests[0].height) == \
        (1024, 768)
    wf["nodes"]["c4"]["inputs"]["hauteur"] = {"node": "a4", "output": "latent"}
    with pytest.raises(CompileError, match="attend INT"):
        compile_workflow(Workflow.model_validate(wf))


# --- Plusieurs générations assemblées ----------------------------------------------------


def test_deux_generations_en_references_d_un_troisieme_debruitage():
    terminals = compile_workflow(Workflow.model_validate(assembled()))
    outputs, followers, upstream, mirrors = Runs._stages(terminals)
    final = outputs["save"]
    assert len(final.sources) == 2 and final.source_slots == {0: 0, 1: 1}
    passes = upstream["save"]
    assert [outputs[k].requests[0].prompt for k in passes] == ["un chat roux",
                                                                "un chapeau bleu"]
    a, b = (outputs[k].requests[0] for k in passes)
    # Chaque branche garde son modèle et ses LoRA.
    assert (a.model, a.loras) == (nodes.DEFAULT_MODEL, [])
    assert b.model == OTHER_MODEL and [lo.name for lo in b.loras] == ["style.safetensors"]
    assert not a.save and not b.save
    assert final.requests[0].model == OTHER_MODEL and not final.requests[0].loras
    assert followers == {passes[0]: ["save"], passes[1]: ["save"]}
    # Les aperçus montrent ces passes, sans les refaire.
    assert mirrors == {"pa": (passes[0], None), "pb": (passes[1], None)}
    assert "pa" not in outputs and "pb" not in outputs


def run_on_fake_worker(tmp_path, wf, engine=None):
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf",
                     inputs_dir=tmp_path / "inputs", outputs_dir=tmp_path / "out")
    client = TestClient(app)
    client.__enter__()
    reg = WorkerRegistration(name="pc", roles=list(StepKind), model=nodes.DEFAULT_MODEL,
                             models=[OTHER_MODEL], loras=["style.safetensors"])
    engine = engine or RefEngine()
    engine.models = []
    lora = tmp_path / "style.safetensors"
    lora.write_bytes(b"")

    def load(model):  # changement de modèle : même faux moteur, noté
        engine.models.append(model)
        return engine

    worker = Worker("", reg, engine, lease_wait_s=0.2, client=client, engine_factory=load,
                    loras_provider=lambda: {"style.safetensors": lora})
    worker.base = ""
    worker.register()
    r = client.post("/v1/runs", json=wf)
    assert r.status_code == 201, r.text
    return client, worker, engine, r.json()


@pytest.mark.parametrize("images", [1, 2])
def test_assemblage_execute_avec_apercus(tmp_path, images):
    wf = assembled(images=images)
    client, worker, engine, run = run_on_fake_worker(tmp_path, wf)
    try:
        assert run["nodes"]["save"]["total"] == images * images
        assert run["nodes"]["pa"]["state"] == "queued"
        while worker.run_once():
            pass
        view = client.get(f"/v1/runs/{run['id']}").json()
        assert view["state"] == "done", view
        # Chaque combinaison des images des deux premières générations, une fois.
        assert len(view["jobs"]) == 2 * images + images * images
        assert view["nodes"]["save"]["done"] == images * images
        assert len(view["nodes"]["save"]["files"]) == images * images
        for p in ("pa", "pb"):
            st = view["nodes"][p]
            assert st["done"] == images and len(st["images"]) == images and not st["files"]
            assert client.get(st["images"][0]).headers["content-type"] == "image/png"
        jobs = [client.get(f"/v1/jobs/{j}").json() for j in view["jobs"]]
        final = [j for j in jobs if j["request"]["prefix"] == "assemblage"]
        pairs = {tuple(j["request"]["images"]) for j in final}
        assert len(pairs) == images * images and all(len(p) == 2 for p in pairs)
        assert {(j["request"]["width"], j["request"]["height"]) for j in final} == \
            {(1360, 768)}
        assert [len(r) for r in engine.refs if r] == [2] * images * images
        assert OTHER_MODEL in engine.models  # changement de modèle entre les étapes
        # Seule l'image finale est enregistrée.
        assert all(not j["file"] for j in jobs if j["request"]["prefix"] != "assemblage")
    finally:
        client.__exit__(None, None, None)


def test_apercu_du_debruitage_dans_chaque_debruitage_de_la_chaine(tmp_path):
    """Pendant l'assemblage, l'aperçu en direct s'affiche dans le Débruitage qui
    travaille (a4, b4 puis c4), jamais dans « Enregistrer l'image » ni les aperçus."""
    seen = []

    class PreviewEngine(RefEngine):
        def denoise(self, embeds, *, progress=None, **kw):
            progress(0.5, b"\xff\xd8preview")
            view = client.get(f"/v1/runs/{run['id']}").json()["nodes"]
            urls = [st["preview"] for st in view.values() if st["preview"]]
            seen.append((view, [client.get(u).content for u in urls]))
            return super().denoise(embeds, **kw)

    client, worker, engine, run = run_on_fake_worker(tmp_path, assembled(),
                                                     PreviewEngine())
    try:
        while worker.run_once():
            pass
        shown = []
        for view, contents in seen:
            with_preview = [k for k, st in view.items() if st["preview"]]
            assert len(with_preview) == 1, view
            (node,) = with_preview
            assert view[node]["state"] == "running"
            assert contents == [b"\xff\xd8preview"]
            shown.append(node)
        assert sorted(shown) == ["a4", "b4", "c4"] and shown[-1] == "c4"
        after = client.get(f"/v1/runs/{run['id']}").json()["nodes"]
        assert not any(st["preview"] for st in after.values())
        assert after["save"]["images"] and after["pa"]["images"]
    finally:
        client.__exit__(None, None, None)


def test_apercu_seul_lance_la_generation_sans_enregistrer(tmp_path):
    wf = {"nodes": {**generation("a", "un phare", nodes.DEFAULT_MODEL),
                    "p": {"type": "PreviewImage",
                          "inputs": {"image": {"node": "a5", "output": "image"}}}}}
    client, worker, _, run = run_on_fake_worker(tmp_path, wf)
    try:
        while worker.run_once():
            pass
        view = client.get(f"/v1/runs/{run['id']}").json()
        assert view["state"] == "done"
        st = view["nodes"]["p"]
        assert st["done"] == 1 and len(st["images"]) == 1 and not st["files"]
        assert not list((tmp_path / "out").glob("**/*.png"))
    finally:
        client.__exit__(None, None, None)


def test_apercu_avant_une_retouche_montre_l_etape_sans_la_refaire(tmp_path):
    # Décodage → Aperçu → Agrandissement → Enregistrer : l'aperçu montre l'image
    # avant agrandissement, prise dans le même job.
    wf = {"nodes": {**generation("a", "un phare", nodes.DEFAULT_MODEL),
                    "p": {"type": "PreviewImage",
                          "inputs": {"image": {"node": "a5", "output": "image"}}},
                    "u": {"type": "Upscale", "widgets": {"facteur": "2"},
                          "inputs": {"image": {"node": "p", "output": "image"}}},
                    "s": {"type": "SaveImage", "widgets": {"prefixe": "grand"},
                          "inputs": {"image": {"node": "u", "output": "image"}}}}}
    outputs, _, _, mirrors = Runs._stages(compile_workflow(Workflow.model_validate(wf)))
    assert list(outputs) == ["s"]
    assert mirrors == {"p": ("s", StepKind.DECODE)}
    assert outputs["s"].requests[0].preview_steps == [StepKind.DECODE]
    # Aperçu puis Enregistrer de la même image : un seul job.
    wf["nodes"]["s"]["inputs"]["image"] = {"node": "p", "output": "image"}
    wf["nodes"].pop("u")
    outputs, _, _, mirrors = Runs._stages(compile_workflow(Workflow.model_validate(wf)))
    assert list(outputs) == ["s"] and mirrors == {"p": ("s", None)}


def test_image_intermediaire_d_apercu_servie_par_le_coordinateur():
    from fresque.protocol import GenerateRequest

    c = Coordinator()
    c.register(WorkerRegistration(name="pc", roles=list(StepKind), model="m"))
    job = c.submit(GenerateRequest(prompt="p", model="m", preview_steps=[StepKind.DECODE],
                                   upscale={"factor": 2}))
    for task in job.tasks:
        task.state, task.worker = "running", "pc"
        c.workers["pc"].busy_with = task.id
        c.complete("pc", task.id, f"{task.kind.value}".encode(), 1.0)
    assert job.state == "done"
    assert c.image(job.id, StepKind.DECODE) == b"decode"
    assert c.image(job.id) == b"upscale"

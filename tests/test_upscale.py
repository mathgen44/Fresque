"""Agrandissement : réseau ESRGAN (poids aléatoires minuscules), tuiles, raffinage,
nœud, étapes du job et worker — sans vrai modèle."""

import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
from test_distributed import MODEL, FakeEngine
from test_references import png
from test_workflow import basic

from fresque import nodes, upscale
from fresque.coordinator import Coordinator, create_app
from fresque.protocol import (
    GenerateRequest,
    StepKind,
    UpscaleSpec,
    WorkerRegistration,
    job_steps,
    runs_model,
)
from fresque.worker import Worker

# --- Poids ESRGAN minuscules, aux deux formats -------------------------------------


def _tiny_net(seed=0, blocks=2):
    torch.manual_seed(seed)
    net = upscale._network(3, 3, 8, blocks, 4, 2)
    for p in net.parameters():  # petits poids : sortie stable, proche d'une constante
        torch.nn.init.normal_(p, std=0.05)
    return net


def _old_format(sd: dict, blocks: int) -> dict:
    """Noms de ce module → noms de l'ESRGAN d'origine (« model.N… »)."""
    out = {}
    names = {"conv_first": "model.0", "conv_body": f"model.1.sub.{blocks}",
             "ups.0": "model.3", "ups.1": "model.6", "conv_hr": "model.8",
             "conv_last": "model.10"}
    for k, v in sd.items():
        if k.startswith("body."):
            _, i, rdb, conv, kind = k.split(".")
            out[f"model.1.sub.{i}.RDB{rdb[-1]}.{conv}.0.{kind}"] = v
        else:
            mod, kind = k.rsplit(".", 1)
            out[f"{names[mod]}.{kind}"] = v
    return out


def _new_format(sd: dict) -> dict:
    """Noms de ce module → noms de BasicSR / Real-ESRGAN (« conv_up1… »)."""
    return {(f"conv_up{int(k.split('.')[1]) + 1}.{k.rsplit('.', 1)[1]}"
             if k.startswith("ups.") else k): v for k, v in sd.items()}


@pytest.fixture
def weights(tmp_path):
    net = _tiny_net()
    sd = net.state_dict()
    folder = tmp_path / "models" / upscale.MODELS_DIR
    folder.mkdir(parents=True)
    torch.save(_old_format(sd, 2), folder / "4x-UltraSharp.pth")
    from safetensors.torch import save_file

    save_file(_new_format(sd), str(folder / "RealESRGAN_x4plus.safetensors"))
    torch.save({"params_ema": _new_format(sd)}, folder / "autre.pth")
    (folder / "vide.pth").write_bytes(b"")
    return tmp_path / "models", net


def test_modeles_trouves_et_choix_par_defaut(weights):
    root, _ = weights
    found = upscale.find_models([root, root / "absent"])
    assert sorted(found) == ["4x-UltraSharp", "RealESRGAN_x4plus", "autre"]
    assert upscale.default_model(found) == "4x-UltraSharp"
    assert upscale.default_model(["b", "RealESRGAN_x4plus"]) == "RealESRGAN_x4plus"
    assert upscale.default_model([]) is None


def test_les_deux_formats_de_poids_donnent_le_meme_reseau(weights):
    root, net = weights
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (12, 10, 3), np.uint8))
    x = torch.from_numpy(np.asarray(image, np.float32) / 255).permute(2, 0, 1)[None]
    with torch.inference_mode():
        expected = (net(x).clamp(0, 1)[0] * 255).round().byte().permute(1, 2, 0).numpy()
    for name in ("4x-UltraSharp.pth", "RealESRGAN_x4plus.safetensors", "autre.pth"):
        up = upscale.Upscaler(root / upscale.MODELS_DIR / name)
        assert up.scale == 4
        out = np.asarray(up.run(image))
        assert out.shape == (48, 40, 3)
        assert np.abs(out.astype(int) - expected.astype(int)).max() <= 1


def test_tuiles_sans_raccord(weights):
    root, _ = weights
    up = upscale.Upscaler(root / upscale.MODELS_DIR / "autre.pth")
    image = Image.fromarray(np.random.default_rng(1).integers(0, 255, (40, 52, 3), np.uint8))
    whole = np.asarray(up.run(image, tile=1000)).astype(int)
    calls = []
    tiled = np.asarray(up.run(image, tile=16, pad=48, progress=calls.append)).astype(int)
    assert np.abs(whole - tiled).max() <= 1
    assert len(calls) == 3 * 4 and calls[-1] == 1.0


def test_architecture_inconnue(tmp_path):
    path = tmp_path / "x.pth"
    torch.save({"foo.weight": torch.zeros(1)}, path)
    with pytest.raises(ValueError, match="architecture non reconnue"):
        upscale.Upscaler(path)


def test_transparence_gardee(weights):
    root, _ = weights
    up = upscale.Upscaler(root / upscale.MODELS_DIR / "autre.pth")
    image = Image.new("RGBA", (6, 6), (200, 10, 10, 0))
    out = up.run(image)
    assert out.mode == "RGBA" and out.size == (24, 24) and out.getpixel((3, 3))[3] == 0


@pytest.mark.parametrize("factor, size", [(1.5, (150, 75)), (2, (200, 100)),
                                          (4, (400, 200))])
def test_facteurs(weights, factor, size):
    root, _ = weights
    up = upscale.Upscaler(root / upscale.MODELS_DIR / "autre.pth")
    image = Image.new("RGB", (100, 50), (90, 120, 30))
    assert upscale.super_resolve(image, up, factor).size == size
    assert upscale.super_resolve(image, None, factor).size == size  # Lanczos seul


def test_debuts_des_tuiles():
    assert upscale.tile_starts(800, 1024, 192) == [0]
    for length in (1025, 1536, 2048, 3000, 4096):
        starts = upscale.tile_starts(length, 1024, 192)
        assert starts[0] == 0 and starts[-1] == length - 1024
        assert all(b - a <= 1024 - 192 for a, b in zip(starts, starts[1:], strict=False))


def _noisy(size, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), np.uint8))


def test_raffinage_identite_sans_raccord():
    image = _noisy((700, 500))
    seen = []

    def generate(tile, index):
        seen.append((tile.size, index))
        return tile

    out = upscale.refine(image, generate, tile=384, overlap=64, keep_low=0)
    assert out.size == image.size
    assert np.abs(np.asarray(out).astype(int) - np.asarray(image).astype(int)).max() <= 1
    assert [i for _, i in seen] == list(range(len(seen))) and len(seen) == 2 * 2
    assert {s for s, _ in seen} == {(384, 384)}


def test_raffinage_garde_les_couleurs_et_les_visages():
    image = _noisy((512, 512))

    def shifted(tile, _i):  # dérive de couleur : basse fréquence, écartée
        return Image.fromarray(np.clip(np.asarray(tile).astype(int) + 30, 0, 255)
                               .astype(np.uint8))

    out = upscale.refine(image, shifted, tile=256, overlap=64, keep_low=3.0)
    diff = np.asarray(out).astype(float) - np.asarray(image).astype(float)
    assert abs(diff.mean()) < 6  # la dérive de +30 est retirée (hors saturation)

    def scrambled(tile, i):  # détails tout autres
        return _noisy(tile.size, seed=10 + i)

    face = (200, 200, 80, 80)
    out = upscale.refine(image, scrambled, tile=256, overlap=64, faces=[face])
    a, b = np.asarray(out).astype(int), np.asarray(image).astype(int)
    assert np.abs(a[230:250, 230:250] - b[230:250, 230:250]).max() <= 1  # visage intact
    assert np.abs(a[20:60, 20:60] - b[20:60, 20:60]).mean() > 10  # ailleurs : raffiné


def test_raffinage_ignore_les_petites_images():
    image = _noisy((200, 900))
    assert upscale.refine(image, lambda t, i: 1 / 0) is image


# --- Demande, étapes, nœud ----------------------------------------------------------


def test_specification_et_etapes():
    spec = UpscaleSpec(factor=2)
    with pytest.raises(ValidationError, match="1,5, 2 ou 4"):
        UpscaleSpec(factor=3)
    with pytest.raises(ValidationError):
        UpscaleSpec(refine=0.9)
    gen = GenerateRequest(prompt="p", upscale=spec, remove_background=True)
    assert job_steps(gen) == (StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE,
                              StepKind.UPSCALE, StepKind.MATTE)
    assert job_steps(GenerateRequest(source_image="x", upscale=spec)) == (StepKind.UPSCALE,)
    assert job_steps(GenerateRequest(source_image="x", upscale=spec,
                                     remove_background=True)) == (StepKind.UPSCALE,
                                                                  StepKind.MATTE)
    assert job_steps(GenerateRequest(source_image="x")) == (StepKind.MATTE,)  # inchangé
    assert not runs_model(gen, StepKind.UPSCALE)
    assert runs_model(gen.model_copy(update={"upscale": UpscaleSpec(refine=0.2)}),
                      StepKind.UPSCALE)
    assert runs_model(gen, StepKind.DENOISE) and not runs_model(gen, StepKind.MATTE)


def _with_upscale(wf, **widgets):
    wf["nodes"]["6"] = {"type": "Upscale", "widgets": widgets,
                        "inputs": {"image": {"node": "4", "output": "image"}}}
    wf["nodes"]["5"]["inputs"]["image"] = {"node": "6", "output": "image"}
    return wf


def test_noeud_sur_image_generee():
    spec = next(n for n in nodes.schema({"upscalers": ["auto", "x"]})["nodes"]
                if n["type"] == "Upscale")
    assert spec["step"] == "upscale" and spec["inputs"][0]["type"] == "IMAGE,REFERENCE"
    assert next(w for w in spec["widgets"] if w["name"] == "reseau")["options"] == ["auto", "x"]
    image = nodes.upscale("6", nodes.Image(nodes.Latent(
        nodes.Conditioning(nodes.Model("m"), "p", "2"), 512, 512, 4, 1.0, 0, 1, "3"), "4"),
        "4", "auto", 0.2, 4, True, " net ")["image"]
    out = nodes.image_output(image, "x")
    req = out.requests[0]
    assert req.upscale.factor == 4 and req.upscale.upscaler == "" and req.upscale.refine == 0.2
    assert req.upscale.prompt == "net" and req.model == "m"
    assert out.step_nodes[StepKind.UPSCALE] == "6"
    with pytest.raises(ValueError, match="déjà agrandie"):
        nodes.upscale("7", image, "2", "auto", 0, 4, True, "")
    with pytest.raises(ValueError, match="image chargée"):
        nodes.upscale("7", image, "2", "auto", 0, 4, True, "", modele=nodes.Model("m"))
    with pytest.raises(ValueError, match="avant l'agrandissement"):
        nodes.face_detail("8", image, 4, 1, 2.0, False, "")
    from dataclasses import replace

    detoured = replace(image, upscale=None, background="9")
    with pytest.raises(ValueError, match="avant la suppression"):
        nodes.upscale("10", detoured, "2", "auto", 0, 4, True, "")


def test_noeud_sur_image_chargee():
    ref = nodes.Reference("img.png", 64, 48, "1")
    image = nodes.upscale("2", ref, "1.5", "RealESRGAN_x4plus", 0.25, 6, False, "",
                          modele=nodes.Model("black-forest-labs/FLUX.2-klein-9B"))["image"]
    req = nodes.image_output(image, "agrandi").requests[0]
    assert req.source_image == "img.png" and req.model.endswith("9B")
    assert req.upscale.upscaler == "RealESRGAN_x4plus" and not req.upscale.protect_faces
    assert job_steps(req) == (StepKind.UPSCALE,)
    with pytest.raises(ValueError, match="LoRA"):
        nodes.upscale("2", ref, "2", "auto", 0.2, 4, True, "",
                      modele=nodes.Model("m", (("l", 1.0),)))


# --- Worker --------------------------------------------------------------------------


class RefiningEngine(FakeEngine):
    """Moteur factice qui sait faire l'img2img : rend la tuile de départ, éclaircie."""

    def denoise(self, embeds, *, width, height, steps, guidance, seed, timings,
                progress=None, init_image=None, strength=1.0, **_):
        self.calls.append(("refine", (width, height), strength))
        return init_image

    def decode(self, latents, timings):
        if isinstance(latents, Image.Image):
            return latents
        return super().decode(latents, timings)


ROLES = [StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE, StepKind.UPSCALE]


def _worker(client, root, engine=None):
    reg = WorkerRegistration(name="pc", roles=ROLES, model=MODEL)
    w = Worker("", reg, engine or FakeEngine(), lease_wait_s=0.2, client=client,
               upscalers_provider=lambda: upscale.find_models([root]))
    w.base = ""
    w.register()
    return w


def _app(tmp_path):
    return create_app(Coordinator(), workflows_dir=tmp_path / "wf", inputs_dir=tmp_path / "in",
                      outputs_dir=tmp_path / "out")


def test_image_generee_agrandie_par_le_worker(tmp_path, weights):
    root, _ = weights
    with TestClient(_app(tmp_path)) as client:
        w = _worker(client, root)
        schema = client.get("/v1/nodes").json()
        reseau = next(x for n in schema["nodes"] if n["type"] == "Upscale"
                      for x in n["widgets"] if x["name"] == "reseau")
        assert reseau["options"] == ["auto", "4x-UltraSharp", "RealESRGAN_x4plus", "autre"]
        run = client.post("/v1/runs", json=_with_upscale(basic(), facteur="2"))
        assert run.status_code == 201, run.text
        while w.run_once():
            pass
        view = client.get(f"/v1/runs/{run.json()['id']}").json()
        assert view["state"] == "done", view
        assert view["nodes"]["6"]["done"] == 1
        image = Image.open(io.BytesIO(client.get(view["nodes"]["5"]["images"][0]).content))
        assert image.size == (16, 16)  # image factice 8×8, agrandie ×2
        assert w._upscaler.name == "4x-UltraSharp"


def test_image_chargee_raffinee(tmp_path, weights):
    root, _ = weights
    with TestClient(_app(tmp_path)) as client:
        image_id = client.post("/v1/uploads?name=p.png", content=png(80, 70, (90, 60, 30))
                               ).json()["id"]
        engine = RefiningEngine()
        w = _worker(client, root, engine)
        wf = {"nodes": {
            "1": {"type": "LoadImage", "widgets": {"image": image_id}},
            "2": {"type": "Upscale", "widgets": {"facteur": "4", "raffinage": 0.3,
                                                  "reseau": "autre"},
                  "inputs": {"image": {"node": "1", "output": "image"}}},
            "3": {"type": "SaveImage", "widgets": {"prefixe": "grand"},
                  "inputs": {"image": {"node": "2", "output": "image"}}},
        }}
        run = client.post("/v1/runs", json=wf)
        assert run.status_code == 201, run.text
        while w.run_once():
            pass
        view = client.get(f"/v1/runs/{run.json()['id']}").json()
        assert view["state"] == "done", view
        out = Image.open(tmp_path / "out" / view["nodes"]["3"]["files"][0])
        assert out.size == (320, 280)
        assert ("refine", (320, 272), 0.3) in engine.calls  # une tuile, multiple de 16


def test_aucun_modele_de_super_resolution(tmp_path):
    with TestClient(_app(tmp_path)) as client:
        w = _worker(client, tmp_path / "vide")
        job = client.post("/v1/jobs", json={"prompt": "p", "upscale": {"factor": 2}}).json()
        while w.run_once():
            pass
        view = client.get(f"/v1/jobs/{job['id']}").json()
        assert view["state"] == "failed" and "upscale_models" in view["error"]

"""Détail du visage : découpe, recalage, recollage, étape « face » — sans modèle."""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_distributed import MODEL
from test_references import png
from test_workflow import RefEngine, basic

from fresque import face_detail as fd
from fresque.coordinator import Coordinator, create_app
from fresque.protocol import GenerateRequest, StepKind, WorkerRegistration, job_steps
from fresque.worker import Worker


def test_decoupe_carree_gardee_dans_l_image():
    # Côté : 2 × 60 ; centre un peu au-dessus du milieu du visage (front, cheveux).
    assert fd.crop_box((100, 100, 50, 60), (1000, 800), 2.0) == (65, 67, 120)
    x, y, side = fd.crop_box((0, 0, 50, 60), (1000, 800), 2.0)
    assert (x, y, side) == (0, 0, 120)  # collée au bord plutôt que coupée
    x, y, side = fd.crop_box((900, 700, 90, 90), (1000, 800), 2.0)
    assert x + side == 1000 and y + side == 800
    assert fd.crop_box((10, 10, 300, 300), (200, 400), 2.0)[2] == 200  # image trop petite


def _portrait():
    """Image texturée (pour la corrélation de phase) avec un « visage » au centre."""
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8), (0, 0), 3)
    return Image.fromarray(base)


def test_visage_regenere_recale_et_recolle():
    image = _portrait()
    seen = {}

    def generate(images, width, height, prompt, attempt=0):
        seen["refs"] = [im.size for im in images]
        seen["prompt"] = prompt
        a = np.asarray(images[0])
        moved = cv2.warpAffine(a, np.float32([[1, 0, 15], [0, 1, -9]]), (width, height),
                               borderMode=cv2.BORDER_REFLECT)
        return Image.fromarray(np.clip(moved.astype(np.int16) + 30, 0, 255).astype(np.uint8))

    out = fd.refine(image, detect=lambda im: [(200, 200, 100, 110)], generate=generate,
                    reference=Image.new("RGB", (300, 400)), margin=2.0, extra="smile")
    # Référence recadrée sur son visage, en carré.
    assert seen["refs"] == [(fd.GEN_SIZE, fd.GEN_SIZE), (fd.REF_SIZE, fd.REF_SIZE)]
    assert "image 2" in seen["prompt"] and seen["prompt"].endswith("smile")
    diff = np.abs(np.asarray(out, np.int16) - np.asarray(image, np.int16))
    assert diff.mean() < 1.0  # décalage et teinte compensés : raccord invisible
    assert diff[:150].max() == 0  # hors de la découpe : intact


def test_sans_visage_image_inchangee():
    image = _portrait()
    out = fd.refine(image, detect=lambda im: [], generate=None)
    assert out is image


def test_etape_dans_le_job():
    req = GenerateRequest(prompt="p", face_detail={}, remove_background=True)
    assert job_steps(req) == (StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE,
                              StepKind.FACE, StepKind.MATTE)


class FakeFaces:
    def boxes(self, image):
        w, h = image.size
        return [(w / 4, h / 4, w / 2, h / 2)]


def test_noeud_et_execution(tmp_path):
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf", inputs_dir=tmp_path / "in",
                     outputs_dir=tmp_path / "out")
    with TestClient(app) as client:
        ref = client.post("/v1/uploads?name=moi.png", content=png(40, 40)).json()["id"]
        engine = RefEngine()
        reg = WorkerRegistration(name="pc", model=MODEL, roles=[
            StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE, StepKind.FACE])
        w = Worker("", reg, engine, lease_wait_s=0.2, client=client,
                   analyzer_factory=FakeFaces)
        w.base = ""
        w.register()
        wf = basic()
        wf["nodes"].update({
            "6": {"type": "FaceDetail",
                  "widgets": {"etapes": 3, "essais": 1, "marge": 1.5,
                              "consignes": "freckles"},
                  "inputs": {"image": {"node": "4", "output": "image"},
                             "reference": {"node": "7", "output": "image"}}},
            "7": {"type": "LoadImage", "widgets": {"image": ref}},
        })
        wf["nodes"]["5"]["inputs"]["image"] = {"node": "6", "output": "image"}
        run = client.post("/v1/runs", json=wf)
        assert run.status_code == 201, run.text
        run = run.json()
        job = client.get(f"/v1/jobs/{run['jobs'][0]}").json()
        assert job["request"]["face_detail"] == {
            "reference": ref, "steps": 3, "margin": 1.5, "prompt": "freckles", "loras": False,
            "attempts": 1}
        while w.run_once():
            pass
        view = client.get(f"/v1/runs/{run['id']}").json()
        assert view["state"] == "done", view
        assert view["nodes"]["6"]["done"] == 1
        # Débruitage principal, puis celui du visage : gros plan + référence recadrée.
        assert engine.refs == [[], [(fd.GEN_SIZE, fd.GEN_SIZE), (fd.REF_SIZE, fd.REF_SIZE)]]


@pytest.mark.parametrize("order", ["matte_first", "loaded_image"])
def test_ordre_des_noeuds_verifie(tmp_path, order):
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf", inputs_dir=tmp_path / "in")
    with TestClient(app) as client:
        wf = basic()
        if order == "matte_first":
            wf["nodes"]["6"] = {"type": "RemoveBackground",
                                "inputs": {"image": {"node": "4", "output": "image"}}}
            source = "6"
        else:
            image = client.post("/v1/uploads?name=a.png", content=png()).json()["id"]
            wf["nodes"]["6"] = {"type": "LoadImage", "widgets": {"image": image}}
            wf["nodes"]["6"]["type"] = "ImageBatch"
            wf["nodes"]["6"]["widgets"] = {"images": [image]}
            wf["nodes"]["8"] = {"type": "RemoveBackground",
                                "inputs": {"image": {"node": "6", "output": "image"}}}
            source = "8"
        wf["nodes"]["7"] = {"type": "FaceDetail",
                            "inputs": {"image": {"node": source, "output": "image"}}}
        wf["nodes"]["5"]["inputs"]["image"] = {"node": "7", "output": "image"}
        r = client.post("/v1/runs", json=wf)
        assert r.status_code == 422
        assert ("avant la suppression" in r.json()["detail"]
                or "image générée" in r.json()["detail"])


def test_recalage_sur_les_points_du_visage():
    """Le modèle cadre le visage 15 % plus grand : la similitude le ramène à sa place."""
    image = _portrait()
    face = (200, 200, 100, 110, 225, 240, 275, 240, 250, 265, 230, 285, 270, 285)

    def detect(im):
        if im.size == image.size:
            return [face]
        # Visage du gros plan généré : celui d'origine, agrandi de 15 % autour du centre.
        x0, y0, side = fd.crop_box(face, image.size, 2.0)
        k, c = fd.GEN_SIZE / side, fd.GEN_SIZE / 2
        pts = [((v - (x0 if i % 2 == 0 else y0)) * k - c) * 1.15 + c
               for i, v in enumerate(face) if i >= 4]
        return [(0, 0, 10, 10, *pts)]

    def generate(images, width, height, prompt, attempt=0):
        a = np.asarray(images[0])
        m = cv2.getRotationMatrix2D((width / 2, height / 2), 0, 1.15)
        return Image.fromarray(cv2.warpAffine(a, m, (width, height),
                                              borderMode=cv2.BORDER_REFLECT))

    out = fd.refine(image, detect=detect, generate=generate, margin=2.0)
    diff = np.abs(np.asarray(out, np.int16) - np.asarray(image, np.int16))
    assert diff.mean() < 0.5


def test_image_avant_retouche_enregistree_sans_seconde_generation(tmp_path):
    """« Enregistrer » sur le Décodage VAE et après le détail du visage : une seule
    génération, qui enregistre les deux images."""
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf",
                     inputs_dir=tmp_path / "in", outputs_dir=tmp_path / "out")
    with TestClient(app) as client:
        engine = RefEngine()
        reg = WorkerRegistration(name="pc", model=MODEL, roles=[
            StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE, StepKind.FACE])
        w = Worker("", reg, engine, lease_wait_s=0.2, client=client,
                   analyzer_factory=FakeFaces)
        w.base = ""
        w.register()
        wf = basic()
        wf["nodes"].update({
            "6": {"type": "FaceDetail", "inputs": {"image": {"node": "4", "output": "image"}}},
            "7": {"type": "SaveImage", "widgets": {"prefixe": "visage"},
                  "inputs": {"image": {"node": "6", "output": "image"}}},
        })
        run = client.post("/v1/runs", json=wf).json()
        assert len(run["jobs"]) == 1
        job = client.get(f"/v1/jobs/{run['jobs'][0]}").json()
        assert job["request"]["keep"] == {"decode": "test"}
        while w.run_once():
            pass
        assert len(engine.refs) == 3  # débruitage principal + 2 essais du visage, une fois
        view = client.get(f"/v1/runs/{run['id']}").json()
        assert view["state"] == "done", view
        before, after = view["nodes"]["5"], view["nodes"]["7"]
        assert before["images"][0].endswith("?step=decode") and before["done"] == 1
        assert before["files"][0].split("/")[1].startswith("test_")
        assert after["files"][0].split("/")[1].startswith("visage_")
        assert client.get(before["images"][0]).status_code == 200
        assert (tmp_path / "out" / before["files"][0]).is_file()


def _landmarks(face, k=1.0):
    """Cadre et 5 points d'un visage (x, y, w, h), éventuellement agrandis de `k`."""
    x, y, w, h = face
    pts = [(0.3, 0.4), (0.7, 0.4), (0.5, 0.6), (0.35, 0.8), (0.65, 0.8)]
    cx, cy = x + w / 2, y + h / 2
    return (x, y, w, h, *[c for px, py in pts
                          for c in ((x + px * w - cx) * k + cx, (y + py * h - cy) * k + cy)])


def test_essais_deformes_ecartes_et_meilleur_garde(caplog):
    """Essai 1 : bouche déplacée (déformé, écarté) ; l'essai 3, le plus ressemblant,
    est gardé."""
    image = _portrait()
    face = (200, 200, 100, 110)
    x0, y0, side = fd.crop_box(face, image.size, 2.0)
    k = fd.GEN_SIZE / side
    good = _landmarks(((face[0] - x0) * k, (face[1] - y0) * k, face[2] * k, face[3] * k))
    bad = list(good)
    bad[12] += 0.3 * good[2]  # coin de la bouche décalé
    current = []

    def detect(im):
        if im.size == image.size:
            return [_landmarks(face)]
        return [tuple(bad) if current and current[-1] == 0 else good]

    def generate(images, width, height, prompt, attempt=0):
        current.append(attempt)
        return images[0]

    scores = {1: 0.5, 2: 0.7}
    caplog.set_level("INFO", logger="fresque.face_detail")
    out = fd.refine(image, detect=detect, generate=generate, attempts=3,
                    reference=image.copy(),
                    compare=lambda *a: scores[current[-1]] if current else 0.4)
    assert out is not image
    assert "essai 1 écarté : visage déformé" in caplog.text
    assert "ressemblance 0.700, avant 0.400" in caplog.text


def test_image_inchangee_si_aucun_essai_ne_fait_mieux():
    image = _portrait()
    face = _landmarks((200, 200, 100, 110))
    out = fd.refine(image, detect=lambda im: [face],
                    generate=lambda *a, **k: a[0][0], reference=image.copy(),
                    compare=lambda *a: 0.6, attempts=2)
    assert out is image

"""Morphologie : rendu, conversions, nœud « Morphologie » et étape de débruitage."""

from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from test_distributed import MODEL
from test_references import png
from test_workflow import RefEngine, basic

from fresque import body, nodes
from fresque.body import mhr, render, sam3d
from fresque.coordinator import Coordinator, create_app
from fresque.protocol import StepKind, WorkerRegistration
from fresque.worker import Worker

MHR_DIR = Path("models/body/mhr")


def test_rendu_profondeur_d_un_carre():
    # Carré de 1 m à 2 m de l'objectif, focale 100 : 50 px de côté au centre.
    v = torch.tensor([[-0.5, -0.5, 2.0], [0.5, -0.5, 2.0], [0.5, 0.5, 2.0], [-0.5, 0.5, 2.0]])
    f = torch.tensor([[0, 1, 2], [0, 2, 3]])
    d = render.rasterize(v, f, 100.0, (64, 64), 128, 128)
    inside = torch.isfinite(d)
    assert 45 * 45 < int(inside.sum()) <= 51 * 51
    assert torch.allclose(d[inside], torch.full_like(d[inside], 2.0), atol=1e-4)
    assert not inside[0, 0] and inside[64, 64]
    img = render.depth_image(d)
    assert img[0, 0] == 0 and img[64, 64] >= 1


def test_profondeur_proche_clair():
    d = torch.full((4, 4), float("inf"))
    d[1, 1], d[2, 2] = 1.0, 3.0
    img = render.depth_image(d)
    assert img[1, 1] == 255 and img[2, 2] == 1 and img[0, 0] == 0


def test_cadrage_sans_deformation():
    im = Image.new("RGB", (100, 200), (255, 255, 255))
    out = body.fit_frame(im, (400, 200))
    assert out.size == (400, 200)
    assert out.getpixel((10, 100)) == (0, 0, 0)  # bande noire
    assert out.getpixel((200, 100)) == (255, 255, 255)


def test_euler_6d_aller_retour():
    angles = torch.tensor([[0.3, -0.7, 1.2], [-1.0, 0.2, -2.5]])
    back = mhr.euler_xyz_from_6d(mhr.six_d_from_euler_xyz(angles))
    assert torch.allclose(back, angles, atol=1e-5)


def test_rotation_globale_dans_l_ordre_de_sam3d():
    # R = Rz(z)·Ry(y)·Rx(x) : angles rendus dans l'ordre (z, y, x).
    x, y, z = 0.2, -0.4, 0.9
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    r = torch.tensor(rz @ ry @ rx, dtype=torch.float32)[None]
    assert torch.allclose(sam3d.global_rot_from_rotmat(r), torch.tensor([[z, y, x]]),
                          atol=1e-5)


def test_conversion_des_cles_du_checkpoint():
    qkv = torch.arange(9.0).repeat_interleave(2).reshape(6, 3)
    sd = {
        "backbone.encoder.storage_tokens": torch.zeros(1, 4, 2),
        "backbone.encoder.blocks.3.attn.qkv.weight": qkv,
        "backbone.encoder.blocks.3.attn.qkv.bias": torch.arange(6.0),
        "backbone.encoder.blocks.3.attn.qkv.bias_mask": torch.ones(6),
        "backbone.encoder.blocks.3.mlp.w3.bias": torch.ones(2),
        "backbone.encoder.blocks.3.ls1.gamma": torch.ones(2),
        "decoder.norm_final.weight": torch.ones(2),
    }
    out = sam3d.SAM3DBody.convert_state_dict(sd)
    p = "backbone.model.layer.3."
    assert torch.equal(out[p + "attention.k_proj.weight"], qkv[2:4])
    assert torch.equal(out[p + "attention.v_proj.bias"], torch.tensor([4.0, 5.0]))
    assert p + "attention.k_proj.bias" not in out  # pas de biais pour les clés
    assert p + "mlp.down_proj.bias" in out and p + "layer_scale1.lambda1" in out
    assert "backbone.embeddings.register_tokens" in out
    assert "decoder.norm_final.weight" in out


def test_recherche_du_checkpoint(tmp_path):
    assert body.find_checkpoint(tmp_path / "models", [tmp_path / "comfy"]) is None
    p = tmp_path / "comfy" / "detection" / "sam-3d-body-dinov3.ckpt"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    assert body.find_checkpoint(tmp_path / "models", [tmp_path / "comfy"]) == p


def test_numeros_des_images_decales():
    assert nodes.shift_images("The person from image 2 next to Image 3.", -1) == \
        "The person from image 1 next to Image 2."


@pytest.mark.skipif(not (MHR_DIR / "lod1.npz").is_file(), reason="fichiers MHR absents")
def test_rig_mhr_forme_neutre():
    rig = mhr.MHR(MHR_DIR)
    v, state = rig(torch.zeros(1, 45), torch.zeros(1, 204))
    assert v.shape == (1, rig.num_vertices, 3) and state.shape[-1] == 8
    height = float(v[0, :, 1].max() - v[0, :, 1].min())
    assert 140 < height < 200  # centimètres
    bigger, _ = rig(torch.zeros(1, 45), torch.cat([torch.zeros(1, 136),
                                                   torch.full((1, 68), 0.1)], 1))
    assert float(bigger[0, :, 1].max() - bigger[0, :, 1].min()) != pytest.approx(height)


# --- Nœud et worker ----------------------------------------------------------------------


def _morphology_workflow(person, pose=None, refs=0, prompt="The person from image 2 at sea"):
    wf = basic(prompt=prompt)
    wf["nodes"]["8"] = {"type": "LoadImage", "widgets": {"image": person}}
    inputs = {"conditionnement": {"node": "2", "output": "conditionnement"},
              "personne": {"node": "8", "output": "image"}}
    if pose:
        wf["nodes"]["10"] = {"type": "LoadImage", "widgets": {"image": pose}}
        inputs["pose"] = {"node": "10", "output": "image"}
    wf["nodes"]["9"] = {"type": "Morphology", "widgets": {"force": 0.8, "esquisse": 2},
                        "inputs": inputs}
    wf["nodes"]["3"]["inputs"]["conditionnement"] = {"node": "9", "output": "conditionnement"}
    wf["nodes"]["3"]["widgets"]["taille_reference"] = True
    for i in range(1, refs + 1):
        wf["nodes"]["3"]["inputs"][f"reference_{i}"] = {"node": "8", "output": "image"}
    return wf


class FakeBody:
    def __init__(self):
        self.estimated = []

    def estimate(self, image, *, fit=1.0, key=None):
        self.estimated.append((image.size, fit))
        return image.size

    def depth_map(self, person, pose, size=None):
        return Image.new("RGB", size or pose, (128, 128, 128))


class LoraEngine(RefEngine):
    def __init__(self):
        super().__init__()
        self.loras = []

    def denoise(self, embeds, *, images=None, loras=None, **kw):
        self.loras.append(loras)
        return super().denoise(embeds, images=images, **kw)


def _run(client, wf, fake_body):
    engine = LoraEngine()
    reg = WorkerRegistration(name="pc", model=MODEL, roles=[
        StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE])
    w = Worker("", reg, engine, lease_wait_s=0.2, client=client,
               remover_factory=object, body_factory=lambda remover: fake_body,
               loras_provider=lambda: {"klein/flux2_klein_9b_refcontrol_depth.safetensors":
                                       Path("depth.safetensors")})
    w.base = ""
    w.register()
    run = client.post("/v1/runs", json=wf)
    assert run.status_code == 201, run.text
    job = client.get(f"/v1/jobs/{run.json()['jobs'][0]}").json()
    while w.run_once():
        pass
    return job, engine


def test_morphologie_avec_photo_de_pose(tmp_path):
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf", inputs_dir=tmp_path / "in")
    with TestClient(app) as client:
        person = client.post("/v1/uploads?name=moi.png", content=png(300, 600)).json()["id"]
        pose = client.post("/v1/uploads?name=pose.png", content=png(640, 480)).json()["id"]
        fake = FakeBody()
        job, engine = _run(client, _morphology_workflow(person, pose), fake)
        req = job["request"]
        assert req["morphology"]["person"] == person and req["morphology"]["pose"] == pose
        assert req["morphology"]["strength"] == 0.8
        assert req["prompt"].startswith("refcontrol. The person from image 2 at sea")
        assert req["prompt"].endswith(nodes.MORPHOLOGY_PROMPT.strip())
        assert req["morphology"]["draft_prompt"].startswith("The person from image 1 at sea")
        assert (req["width"], req["height"]) == (640, 480)  # cadrage de la pose
        assert req["images"] == []
        # Carte (taille de l'image), puis la photo de la personne ; LoRA de profondeur.
        assert engine.refs == [[(640, 480), (300, 600)]]
        assert engine.loras == [[(Path("depth.safetensors"), 0.8)]]
        assert fake.estimated == [((300, 600), 1.0), ((640, 480), 0)]


def test_morphologie_sans_pose_esquisse_d_abord(tmp_path):
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf", inputs_dir=tmp_path / "in")
    with TestClient(app) as client:
        person = client.post("/v1/uploads?name=moi.png", content=png(300, 600)).json()["id"]
        fake = FakeBody()
        job, engine = _run(client, _morphology_workflow(person), fake)
        assert (job["request"]["width"], job["request"]["height"]) == (512, 768)
        # Esquisse (photo seule, sans LoRA de profondeur), puis la génération guidée.
        assert engine.refs == [[(300, 600)], [(512, 768), (300, 600)]]
        assert engine.loras[0] == [] and engine.loras[1][0][1] == 1.0 or \
            engine.loras[1] == [(Path("depth.safetensors"), 0.8)]
        assert [f for _, f in fake.estimated] == [1.0, 0]


def test_morphologie_compte_dans_les_references(tmp_path):
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf", inputs_dir=tmp_path / "in")
    with TestClient(app) as client:
        person = client.post("/v1/uploads?name=moi.png", content=png()).json()["id"]
        r = client.post("/v1/runs", json=_morphology_workflow(person, refs=3))
        assert r.status_code == 422
        assert "Morphologie" in r.json()["detail"]


def test_birefnet_partage_entre_les_voies():
    """Détourage (voie d'encodage) et Morphologie (voie principale) : une seule copie."""
    made, received = [], []
    reg = WorkerRegistration(name="pc", model=MODEL, roles=[StepKind.DENOISE])
    w = Worker("", reg, LoraEngine(), lease_wait_s=0.2, client=object(),
               remover_factory=lambda: made.append(object()) or made[-1],
               body_factory=lambda remover: received.append(remover) or object())
    lane = w.encoder_lane(client=object())
    assert lane._background() is w._background() is made[0]
    w._body_estimator()
    assert received == made and len(made) == 1

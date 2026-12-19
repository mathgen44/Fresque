"""Entraînement de LoRA FLUX 3 : seaux et projets, réseau LoRA (sur un transformer
FLUX 3 miniature), relecture par le chargeur d'inférence, réservation du GPU, API de
l'éditeur — sans GPU."""

import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fresque.coordinator import Coordinator, create_app
from fresque.protocol import GenerateRequest, Heartbeat, WorkerRegistration
from fresque.training import dataset as ds
from fresque.training import trainer as tr

torch = pytest.importorskip("torch")


# --- Seaux et images --------------------------------------------------------------------


@pytest.mark.parametrize("resolution", ds.RESOLUTIONS)
def test_seaux_multiples_de_16_et_sous_la_surface(resolution):
    buckets = ds.buckets(resolution)
    assert (resolution, resolution) in buckets
    for w, h in buckets:
        assert w % 16 == 0 and h % 16 == 0
        assert w * h <= resolution * resolution
        assert w * h >= 0.85 * resolution * resolution
        assert max(w / h, h / w) <= ds.MAX_ASPECT + 0.1


def test_seau_au_rapport_le_plus_proche():
    assert ds.bucket_for(1000, 1000, 768) == (768, 768)
    w, h = ds.bucket_for(1920, 1080, 1024)
    assert abs(w / h - 16 / 9) < 0.05
    w, h = ds.bucket_for(800, 1200, 768)
    assert h > w and abs(w / h - 2 / 3) < 0.05
    w, h = ds.bucket_for(5000, 500, 512)  # trop allongée : rognée à 2,5:1
    assert abs(w / h - 2.5) < 0.1


def test_image_redimensionnee_et_rognee(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGBA", (300, 200), (255, 0, 0, 0)).save(path)  # transparente : fond blanc
    image, upscaled = ds.prepare_image(path, 512)
    assert image.size == ds.bucket_for(300, 200, 512)
    assert upscaled
    assert image.mode == "RGB" and image.getpixel((5, 5)) == (255, 255, 255)
    Image.new("RGB", (2000, 1000), (0, 0, 255)).save(path)
    image, upscaled = ds.prepare_image(path, 512)
    assert not upscaled and image.size == ds.bucket_for(2000, 1000, 512)


def test_declencheur_et_nom_de_projet():
    assert ds.with_trigger("a red cube", "zorb") == "zorb, a red cube"
    assert ds.with_trigger("photo of Zorb on a desk", "zorb") == "photo of Zorb on a desk"
    assert ds.with_trigger("a zorbish cube", "zorb") == "zorb, a zorbish cube"
    assert ds.with_trigger("photo of zorb on a desk", "zorb") == "photo of zorb on a desk"
    assert ds.with_trigger("", "zorb") == "zorb"
    assert ds.with_trigger("a cube", "") == "a cube"
    assert ds.slug("Ma mascotte !") == "Ma_mascotte"
    with pytest.raises(ValueError):
        ds.slug(" ?! ")


def make_images(folder, count=3):
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(count):
        Image.new("RGB", (64 + 16 * k, 48), (k * 40, 90, 200)).save(folder / f"img{k}.png")
    (folder / "img0.txt").write_text("a blue square, existing caption", encoding="utf-8")
    (folder / "notes.md").write_text("pas une image", encoding="utf-8")


def test_projet_cree_relu_et_rescanne(tmp_path):
    images = tmp_path / "photos"
    make_images(images)
    directory, project = ds.open_project(tmp_path / "training", "essai", images)
    assert [i.file for i in project.images] == ["img0.png", "img1.png", "img2.png"]
    assert project.images[0].caption == "a blue square, existing caption"  # img0.txt
    assert (project.images[1].width, project.images[1].height) == (80, 48)
    project.images[1].include = False
    project.images[2].caption = "edited"
    project.trigger = "blu"
    project.save(directory)
    (images / "img0.png").unlink()
    Image.new("RGB", (32, 32)).save(images / "new.png")
    _, again = ds.open_project(tmp_path / "training", "essai")
    assert [i.file for i in again.images] == ["img1.png", "img2.png", "new.png"]
    assert not again.images[0].include and again.images[1].caption == "edited"
    assert again.caption_for_training(again.images[1]) == "blu, edited"
    with pytest.raises(ValueError):
        ds.open_project(tmp_path / "training", "inconnu")


def test_reglages_inconnus_ignores():
    s = ds.Settings.from_dict({"steps": 10, "rank": 8, "obsolete": 1})
    assert (s.steps, s.rank, s.resolution) == (10, 8, 768)


# --- Réseau LoRA --------------------------------------------------------------------------


def tiny_flux3():
    pytest.importorskip("diffusers")
    from diffusers import Flux3Transformer2DModel

    torch.manual_seed(0)
    return Flux3Transformer2DModel(
        in_channels=8, cond_in_channels=8, num_layers=1, num_single_layers=1,
        attention_head_dim=16, num_attention_heads=2, joint_attention_dim=24,
        mlp_ratio=3.0, axes_dims_rope=(4, 4, 4, 4)).eval()


def forward(model, x=None):
    torch.manual_seed(1)
    x = torch.randn(1, 16, 8) if x is None else x
    img_ids = torch.zeros(16, 4)
    img_ids[:, 2] = torch.arange(16) // 4
    img_ids[:, 3] = torch.arange(16) % 4
    return model(hidden_states=x, encoder_hidden_states=torch.randn(1, 4, 24),
                 timestep=torch.tensor([0.5]), img_ids=img_ids,
                 txt_ids=torch.zeros(4, 4), return_dict=False)[0]


def test_noms_bfl_aller_retour():
    from fresque.training.network import bfl_name, diffusers_name

    pairs = {
        "mode_blocks.image.3.attn.to_q": "content_mode_blocks.image.3.q_proj",
        "txt_mode_blocks.1.attn.to_out.0": "txt_mode_blocks.1.attn_out",
        "single_transformer_blocks.7.ff.linear_in": "single_blocks.7.mlp_in",
        "single_transformer_blocks.0.ff.linear_out": "single_blocks.0.mlp_out",
    }
    for d, b in pairs.items():
        assert bfl_name(d) == b and diffusers_name(b) == d


def test_reseau_part_du_modele_d_origine_et_apprend(tmp_path):
    from fresque.training.network import LoraNetwork

    model = tiny_flux3()
    model.requires_grad_(False)
    with torch.no_grad():
        reference = forward(model)
    net = LoraNetwork(model, rank=4, device="cpu")
    # image (4 + 2) + texte (6) + commun (6) ; image_cond laissé de côté
    assert len(net.modules) == 18
    assert not any("image_cond" in n for n in net.modules)
    net.attach()
    out = forward(model)
    assert torch.allclose(out, reference, atol=1e-6)  # B = 0 au départ
    out.square().mean().backward()
    assert all(b.grad is not None for _, b in net.params.values())
    opt = torch.optim.SGD(net.parameters(), lr=1.0)
    opt.step()
    with torch.no_grad():
        changed = forward(model)
    assert not torch.allclose(changed, reference, atol=1e-6)
    net.detach()
    with torch.no_grad():
        assert torch.allclose(forward(model), reference, atol=1e-6)

    # Enregistré au format BFL / ai-toolkit, relu par le chargeur d'inférence de Fresque :
    # mêmes couches, même effet.
    from fresque import lora

    path = tmp_path / "loras" / "essai.safetensors"
    net.save(path, {"fresque_trigger": "x"})
    keys = set(__import__("safetensors.torch", fromlist=["load_file"]).load_file(path))
    assert "diffusion_model.content_mode_blocks.image.0.q_proj.lora_A.weight" in keys
    assert "diffusion_model.single_blocks.0.mlp_out.alpha" in keys
    info = lora.scan([tmp_path])["essai.safetensors"]
    assert info.family == "flux3" and info.rank == 4 and info.problem is None
    manager = lora.LoraManager(model, family="flux3")
    manager.apply([(path, 1.0)])
    with torch.no_grad():
        loaded = forward(model)
    assert torch.allclose(loaded, changed, atol=2e-2, rtol=2e-2)  # BF16 dans le fichier
    manager.apply([])

    # Reprise : matrices FP32 rechargées à l'identique.
    other = LoraNetwork(model, rank=4, device="cpu", seed=5)
    other.load_raw_state(net.raw_state())
    for name, (a, b) in net.params.items():
        assert torch.equal(other.params[name][0], a) and torch.equal(other.params[name][1], b)


# --- Suivi --------------------------------------------------------------------------------


def test_courbe_de_perte_reduite():
    points = [[i, float(i)] for i in range(1, 1001)]
    small = tr.downsample(points, 100)
    assert len(small) <= 100
    assert small[0][0] < 10 and small[-1][0] > 990


def test_statut_ecrit_et_repris(tmp_path):
    status = tr.Status(tmp_path, "train")
    status.update(force=True, state="training", step=3, losses=[[1, 0.5]],
                  samples=[{"step": 0, "files": ["a.jpg"]}])
    assert tr.read_status(tmp_path)["step"] == 3
    again = tr.Status(tmp_path, "train")  # reprise : courbe et échantillons gardés
    assert again.data["losses"] == [[1, 0.5]] and again.data["samples"][0]["step"] == 0
    assert tr.Status(tmp_path, "caption").data["losses"] == []


def test_sans_serveur_pas_de_reservation():
    with tr.GpuHold(None) as hold:
        assert not hold.active


# --- Réservation du GPU ---------------------------------------------------------------------


def reg(name):
    return WorkerRegistration(name=name, roles=["encode", "denoise", "decode"],
                              model=GenerateRequest(prompt="x").model)


def test_reservation_du_gpu_met_les_workers_en_pause():
    clock = type("C", (), {"t": 0.0})()
    c = Coordinator(clock=lambda: clock.t)
    c.register(reg("pc"))
    assert c.heartbeat("pc", Heartbeat()).hold is None
    c.set_hold("Entraînement d'un LoRA", 60)
    assert c.heartbeat("pc", Heartbeat()).hold == "Entraînement d'un LoRA"
    clock.t += 61  # non renouvelée : elle tombe d'elle-même
    assert c.heartbeat("pc", Heartbeat()).hold is None
    c.set_hold("x", 60)
    c.clear_hold()
    assert c.hold_reason() is None


def test_worker_rend_la_vram_quand_le_gpu_est_reserve():
    from fresque.worker import Worker

    class Engine:
        released = 0

        def release_vram(self):
            self.released += 1

    w = Worker("", reg("pc"), Engine(), lease_wait_s=0.1)
    w._set_hold("Entraînement d'un LoRA")
    assert w.paused and w.engine.released == 1
    w._set_hold(None)
    assert not w.paused


def test_routes_de_reservation():
    with TestClient(create_app(Coordinator())) as client:
        r = client.post("/v1/gpu/hold", json={"reason": "essai", "seconds": 30})
        assert r.status_code == 200 and r.json()["hold"] == "essai"
        assert client.app.state.coordinator.hold_reason() == "essai"
        assert client.delete("/v1/gpu/hold").status_code == 204
        assert client.app.state.coordinator.hold_reason() is None


# --- API de l'éditeur -----------------------------------------------------------------------


def test_api_projet_vignettes_et_reglages(tmp_path, monkeypatch):
    images = tmp_path / "photos"
    make_images(images)
    monkeypatch.chdir(tmp_path)
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf",
                     training_dir=tmp_path / "training")
    with TestClient(app) as client:
        assert client.get("/v1/training/projects").json() == []
        browse = client.get("/v1/training/browse", params={"path": str(tmp_path)}).json()
        assert any(d["name"] == "photos" for d in browse["dirs"])
        r = client.post("/v1/training/projects", json={"name": "essai", "folder": str(images)})
        assert r.status_code == 201, r.text
        p = r.json()
        assert len(p["images"]) == 3 and p["presets"]["rapide"]["resolution"] == 512
        r = client.put("/v1/training/projects/essai", json={
            "trigger": "blu", "settings": {"steps": 200, "rank": 8},
            "caption_mode": "subject",
            "images": [{"file": "img1.png", "include": False},
                       {"file": "img2.png", "caption": "a teal rectangle"},
                       {"file": "../ailleurs.png", "include": False}]})
        p = r.json()
        assert p["trigger"] == "blu" and p["settings"]["steps"] == 200
        assert p["caption_mode"] == "subject"
        assert [i["include"] for i in p["images"]] == [True, False, True]
        assert p["summary"] == {"name": "essai", "folder": str(images.resolve()),
                                "images": 3, "selected": 2, "captioned": 2, "state": None,
                                    "machine": None}
        thumb = client.get("/v1/training/projects/essai/thumb",
                           params={"file": "img2.png", "size": 160})
        assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
        assert client.get("/v1/training/projects/essai/thumb",
                          params={"file": "../x.png"}).status_code == 404
        assert client.get("/v1/training/projects/essai/samples/..%2Fproject.json"
                          ).status_code == 404
        status = client.get("/v1/training/projects/essai/status").json()
        assert status["captions"]["img2.png"] == "a teal rectangle" and not status["running"]
        saved = json.loads((tmp_path / "training" / "essai" / "project.json").read_text("utf-8"))
        assert saved["settings"]["rank"] == 8
        assert client.get("/v1/training/projects/inconnu").status_code == 404
        # Arrêt : fichier « stop » posé pour le processus d'entraînement.
        assert client.post("/v1/training/projects/essai/stop").status_code == 204
        assert (tmp_path / "training" / "essai" / "stop").is_file()


def test_lancement_refuse_si_un_travail_tourne(tmp_path, monkeypatch):
    images = tmp_path / "photos"
    make_images(images)
    monkeypatch.chdir(tmp_path)
    app = create_app(Coordinator(), workflows_dir=tmp_path / "wf",
                     training_dir=tmp_path / "training")
    started = []

    class FakeProc:
        pid = 1

        def poll(self):
            return None

        def wait(self):
            return 0

    def fake_popen(args, **kw):
        started.append(args)
        return FakeProc()

    monkeypatch.setattr("fresque.training.api.subprocess.Popen", fake_popen)
    with TestClient(app) as client:
        client.post("/v1/training/projects", json={"name": "essai", "folder": str(images)})
        r = client.post("/v1/training/projects/essai/run", json={"action": "caption"})
        assert r.status_code == 200 and r.json()["running"]
        args = started[0]
        assert args[args.index("train-lora"):args.index("--serveur")] == [
            "train-lora", "--nom", "essai", "--action", "caption"]
        r = client.post("/v1/training/projects/essai/run", json={"action": "train"})
        assert r.status_code == 409


def test_consigne_de_description():
    from fresque.pipelines import pup

    conv = pup.caption_messages()
    assert conv[0]["role"] == "system" and "training captions" in conv[0]["content"]
    assert conv[1]["content"][0] == {"type": "image"}
    assert "never invent text" in pup.CAPTION_SYSTEM
    assert "zorb" in pup.caption_messages("zorb")[1]["content"][1]["text"]
    subject = pup.caption_messages("zorb", subject=True)[1]["content"][1]["text"]
    assert "the subject" in subject and "zorb" not in subject  # nommé après coup
    assert pup.name_subject("The subject sits; the main subject smiles.", "zorb") == \
        "zorb sits; zorb smiles."
    assert pup.name_subject("the subject", "") == "the subject"
    leaked = ("Photo of the subject on a bench. Its exact colors, fur and eyes are not "
              "described here. A park behind.")
    assert pup.name_subject(leaked, "zorb") == "Photo of zorb on a bench. A park behind."


def test_commande_train_lora_analysee():
    from fresque.cli import build_parser

    args = build_parser().parse_args(["train-lora", "photos", "--nom", "essai", "--preset",
                                      "rapide", "--declencheur", "zorb", "--pas", "300"])
    assert (args.dossier, args.nom, args.preset, args.pas, args.action) == \
        ("photos", "essai", "rapide", 300, "all")

"""FLUX.2 Klein : référence d'édition au-delà de 1 Mpx, mise à la taille de l'image
produite au lieu d'être ramenée à 1 Mpx — sans les vrais poids."""

import pytest
import torch

pytest.importorskip("diffusers")

from fresque.pipelines import flux2_klein  # noqa: E402


class _Scheduler:
    def step(self, *args, **kwargs):  # remplacée pendant le débruitage
        raise AssertionError


class _Pipe:
    """Reproduit le prétraitement des références du pipeline diffusers : toute référence
    de plus de 1 Mpx passe par `_resize_to_target_area` (plafond de 1 Mpx)."""

    def __init__(self):
        from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor

        self.image_processor = Flux2ImageProcessor()
        self.scheduler = _Scheduler()
        self.seen = []

    def __call__(self, *, image=None, **kwargs):
        for img in image or []:
            if img.width * img.height > 1024 * 1024:
                img = self.image_processor._resize_to_target_area(img, 1024 * 1024)
            self.seen.append(img.size)
        return type("Out", (), {"images": torch.zeros(1)})()


def _engine():
    engine = flux2_klein.Flux2Klein.__new__(flux2_klein.Flux2Klein)
    engine.device = torch.device("cpu")
    engine.residency = None
    engine._loras = None
    engine.vram_warning = None
    engine.pipe = _Pipe()
    return engine


def _denoise(engine, images, width, height):
    engine.denoise(torch.zeros(1, 4, 8), width=width, height=height, steps=1, guidance=1.0,
                   seed=0, timings=flux2_klein.StageTimings(), images=images)
    return engine.pipe.seen


def test_reference_d_edition_a_la_taille_de_la_sortie():
    """Sortie de 2,6 Mpx au cadrage de la référence : la référence arrive au pipeline à
    la taille de la sortie, plafond de 1 Mpx levé le temps du débruitage."""
    from PIL import Image

    engine = _engine()
    photo = Image.new("RGB", (1440, 1792))
    assert _denoise(engine, [photo], 1440, 1792) == [(1440, 1792)]
    # Photo plus petite que la sortie (agrandissement) : mise à l'échelle de la sortie.
    engine.pipe.seen.clear()
    assert _denoise(engine, [Image.new("RGB", (1024, 1280))], 1440, 1792) == [(1440, 1792)]
    # Le plafond est rendu au pipeline ensuite.
    assert "_resize_to_target_area" not in engine.pipe.image_processor.__dict__


def test_autres_references_inchangees():
    """Sortie sous 1 Mpx, plusieurs références ou autre cadrage : prétraitement ordinaire
    du pipeline (référence ramenée à 1 Mpx)."""
    from PIL import Image

    photo = Image.new("RGB", (1440, 1792))
    for images, width, height in [([photo], 896, 1120), ([photo, photo], 1440, 1792),
                                  ([Image.new("RGB", (1920, 1080))], 1440, 1792)]:
        engine = _engine()
        seen = _denoise(engine, images, width, height)
        assert all(w * h <= 1024 * 1024 for w, h in seen), (images, width, height)


def test_reference_d_edition_refusee_si_la_vram_manque(monkeypatch):
    """Référence d'édition trop grande pour la VRAM libre : ramenée à 1 Mpx, plutôt qu'un
    débruitage qui déborde en RAM partagée."""
    from PIL import Image

    gib = 2**30
    engine = _engine()
    engine.residency = object()
    engine.pipe.transformer = type("T", (), {"config": type(
        "C", (), {"num_attention_heads": 32, "attention_head_dim": 128})()})()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    photo = Image.new("RGB", (1440, 1792))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (4 * gib, 16 * gib))
    assert engine._edit_reference([photo], 1440, 1792) is None
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (15 * gib, 16 * gib))
    assert engine._edit_reference([photo], 1440, 1792)[0].size == (1440, 1792)
    # Klein 9B en NF4, ~10 Go libres : pic réel ~7,2 Go, la référence est alignée ;
    # le même transformer en FP8 déborderait (pic réel ~10 Go à 2,6 Mpx).
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (10 * gib, 16 * gib))
    engine.formats = {"transformer": "nf4"}
    assert engine._edit_reference([photo], 1440, 1792)[0].size == (1440, 1792)
    engine.formats = {"transformer": "fp8dyn"}
    assert engine._edit_reference([photo], 1440, 1792) is None
    # Klein 9B en FP8, ~6 Go libres, sortie 1152 × 1440 : débordement mesuré (pic
    # 16,7 Go réservés sur 16 Go), référence ramenée à 1 Mpx.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (6 * gib, 16 * gib))
    assert engine._edit_reference([photo], 1152, 1440) is None


def test_fonctions_de_cadrage_partagees_avec_flux3():
    from fresque.pipelines import flux3_klein

    assert flux3_klein.edit_framing is flux2_klein.edit_framing
    assert flux3_klein.fit_to_output is flux2_klein.fit_to_output

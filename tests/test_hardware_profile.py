import json

import pytest

from fresque import hardware_profile as hp


@pytest.mark.parametrize(
    ("cc", "arch"),
    [((7, 5), "Turing"), ((8, 6), "Ampere"), ((8, 9), "Ada"), ((9, 0), "Hopper"),
     ((10, 0), "Blackwell"), ((12, 0), "Blackwell")],
)
def test_architecture_name(cc, arch):
    assert hp.architecture_name(cc) == arch


def test_formats_par_architecture():
    assert "fp8" not in hp.supported_formats((8, 6))
    assert "bf16" in hp.supported_formats((8, 6))
    assert "fp8" in hp.supported_formats((8, 9))
    assert "nvfp4" not in hp.supported_formats((8, 9))
    assert "nvfp4" in hp.supported_formats((12, 0))
    assert "bf16" not in hp.supported_formats((7, 5))


@pytest.mark.parametrize(
    ("vram", "tier"),
    [(None, "cpu"), (0, "cpu"), (8192, "entree"), (12288, "milieu"), (16303, "milieu"),
     (24576, "haut")],
)
def test_tier(vram, tier):
    assert hp.tier_for(vram) == tier


def test_torch_supports_detecte_build_trop_ancien():
    gpu = hp.GPUInfo(0, "RTX 5070 Ti", 16303, 15000, (12, 0))
    old = hp.TorchInfo("2.1.2+cu118", "11.8", True, ["sm_50", "sm_86", "sm_90"])
    new = hp.TorchInfo("2.9.0+cu128", "12.8", True, ["sm_86", "sm_90", "sm_120"])
    assert not hp.torch_supports(gpu, old)
    assert hp.torch_supports(gpu, new)


def test_detect_ne_plante_pas():
    profile = hp.detect(include_torch=False)
    assert profile.ram_total_mib > 0
    json.dumps(profile.to_dict())


def test_pilote_trop_ancien_pour_cuda_13():
    assert "580" in hp._driver_too_old("576.02", "13.2")
    assert hp._driver_too_old("621.40", "13.2") is None
    assert hp._driver_too_old(None, "13.2") is None

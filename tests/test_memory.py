"""Détail de la mémoire : taille réelle des poids, quantifiés compris."""

import pytest
import torch

from fresque import metrics


def test_taille_des_modules_et_tenseurs():
    lin = torch.nn.Linear(256, 128, bias=True).to(torch.bfloat16)
    sizes = metrics.module_memory(lin)
    assert sizes == {"vram": 0, "ram": (256 * 128 + 128) * 2}
    item = metrics.memory_item("x", "model", "bf16", {"ram": 3 * metrics.MIB})
    assert item == {"name": "x", "kind": "model", "detail": "bf16", "vram_mib": 0, "ram_mib": 3}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU requis")
def test_tenseur_quantifie_int8_compte_ses_donnees_internes():
    from fresque.quantize import quantize_module

    lin = torch.nn.Sequential(torch.nn.Linear(1024, 1024, bias=False)).to(torch.bfloat16)
    quantize_module(lin, "int8wo", "cuda")
    sizes = metrics.module_memory(lin)
    # INT8 : environ 1 octet par poids (+ échelles), soit à peu près la moitié du BF16.
    assert sizes["ram"] == 0
    assert 1024 * 1024 <= sizes["vram"] < 1.2 * 1024 * 1024


def test_rapport_memoire_du_worker():
    from fresque.protocol import GenerateRequest, Metrics, StepKind, WorkerRegistration
    from fresque.worker import Worker

    class Engine:
        strategy = "gpu"

        def memory_report(self):
            return [metrics.memory_item("transformer", "model", "fp8dyn",
                                        {"vram": 100 * metrics.MIB})]

    reg = WorkerRegistration(name="pc", roles=list(StepKind),
                             model=GenerateRequest(prompt="x").model)
    w = Worker("", reg, Engine(), client=object(), sampler=object())
    w.local_blobs["a"] = b"x" * (2 * metrics.MIB)
    report = w.memory_report()
    assert report["strategy"] == "gpu" and report["model"] == reg.model
    assert [(i["name"], i["vram_mib"], i["ram_mib"]) for i in report["items"]] == [
        ("transformer", 100, 0), ("intermédiaires", 0, 2)]
    assert report["process_ram_mib"] > 0
    Metrics(cpu=1, ram_used_mib=1, ram_total_mib=2, memory=report)  # format accepté


def test_alerte_vram_quand_le_debruitage_ne_tient_pas():
    from fresque.pipelines.flux2_klein import denoise_need_bytes, vram_warning

    gib = 2**30
    # Klein 9B (largeur 4096), 1024×1280 et une référence de 1 Mpx : ~6 Go.
    need = denoise_need_bytes(1024, 1280, [(1024, 1024)], 4096)
    assert 5.5 * gib < need < 6.5 * gib
    msg = vram_warning(need, 3 * gib, 3.6 * gib)
    assert msg and "il manque ~" in msg and "autres applications : 3,6 Go" in msg
    assert vram_warning(need, need + gib, 0) is None
    assert vram_warning(need, need - 100 * 2**20, 0) is None  # tolérance

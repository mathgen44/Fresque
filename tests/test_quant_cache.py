import importlib.util

import pytest
import torch
from torch import nn

from fresque import quant_cache
from fresque.quantize import quantize_module

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU CUDA requis")


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(256, 512)
        self.b = nn.Linear(512, 256)
        # Buffer non persistant : absent du cache, il doit être recalculé à la construction.
        self.register_buffer("freq", torch.arange(4.0), persistent=False)

    def forward(self, x):
        return self.b(torch.relu(self.a(x))) + self.freq.sum()


def _formats():
    fmts = []
    if importlib.util.find_spec("torchao"):
        fmts.append("int8wo")
        if torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9):
            fmts.append("fp8dyn")
    if importlib.util.find_spec("bitsandbytes"):
        fmts.append("nf4")
    return fmts


@needs_cuda
@pytest.mark.parametrize("fmt", _formats())
def test_aller_retour_identique(tmp_path, fmt):
    from accelerate import init_empty_weights

    torch.manual_seed(0)
    x = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda")
    fresh = Net().to(torch.bfloat16)
    quantize_module(fresh, fmt, "cuda")
    expected = fresh(x)

    path = quant_cache.cache_path(tmp_path, "modele", "rev", "net", fmt)
    quant_cache.save(fresh, path)
    assert path.is_file()

    with init_empty_weights(include_buffers=False):
        loaded = Net()
    quant_cache.load_into(loaded, path, fmt)
    loaded.to("cuda")
    assert torch.equal(loaded(x), expected)


def test_chemin_depend_du_format_et_des_versions(tmp_path):
    a = quant_cache.cache_path(tmp_path, "m", "r1", "transformer", "bf16")
    assert a != quant_cache.cache_path(tmp_path, "m", "r2", "transformer", "bf16")
    assert a != quant_cache.cache_path(tmp_path, "m", "r1", "text_encoder", "bf16")
    assert f"s{quant_cache.SCHEME_VERSION}" in a.name
    assert "torch" in a.name

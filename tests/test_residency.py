from fresque.residency import Residency


class FakeModule:
    def __init__(self):
        self.device = "cpu"
        self.moves = 0

    def to(self, device):
        self.device = device
        self.moves += 1
        return self


def make(budget):
    mods = {n: FakeModule() for n in ("text_encoder", "transformer", "vae")}
    sizes = {"text_encoder": 7672, "transformer": 7392, "vae": 160}
    return Residency(mods, sizes, budget), mods


def test_tout_tient():
    r, mods = make(float("inf"))
    for n in mods:
        r.ensure(n)
    assert all(m.device == "cuda" for m in mods.values())


def test_transformer_reste_resident_quand_le_prompt_est_en_cache():
    r, mods = make(11000)
    r.ensure("text_encoder")
    r.ensure("transformer")  # évince l'encodeur
    r.ensure("vae")          # tient à côté du transformer
    assert mods["text_encoder"].device == "cpu"
    assert mods["transformer"].device == "cuda"
    # Images suivantes avec embedding en cache : aucun transfert.
    moves = mods["transformer"].moves
    r.ensure("transformer")
    r.ensure("vae")
    assert mods["transformer"].moves == moves
    assert r.used_mib <= 11000


def test_liberation_apres_eviction_seulement():
    calls = []
    mods = {n: FakeModule() for n in ("a", "b")}
    r = Residency(mods, {"a": 6, "b": 6}, 10, release=lambda: calls.append(1))
    r.ensure("a")
    assert calls == []
    r.ensure("b")  # évince a
    assert calls == [1]


def test_eviction_lru():
    r, mods = make(8000)
    r.ensure("vae")
    r.ensure("transformer")
    r.ensure("vae")           # vae devient le plus récent
    r.ensure("text_encoder")  # évince transformer puis vae
    assert mods["transformer"].device == "cpu"
    assert mods["text_encoder"].device == "cuda"

from fresque.scheduler import choose_memory_strategy

KLEIN_4B = {"text_encoder": 7680, "transformer": 7390, "vae": 160}


def test_sans_gpu():
    assert choose_memory_strategy(None, KLEIN_4B) == "cpu"


def test_24go_tout_sur_gpu():
    assert choose_memory_strategy(23000, KLEIN_4B) == "gpu"


def test_16go_un_composant_a_la_fois():
    assert choose_memory_strategy(13000, KLEIN_4B) == "offload"


def test_8go_par_blocs():
    assert choose_memory_strategy(7500, KLEIN_4B) == "sequential"

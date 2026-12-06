from fresque.scheduler import activation_margin_mib, choose_memory_strategy, plan_pipeline

KLEIN_4B = {"text_encoder": 6132, "transformer": 7392, "vae": 160}
KLEIN_FACTORS = {
    "text_encoder": {"bf16": 1.0, "int8wo": 0.55, "fp8dyn": 0.55, "nf4": 0.32},
    "transformer": {"bf16": 1.0, "int8wo": 0.50, "fp8dyn": 0.50, "nf4": 0.26},
}
ALL = ["bf16", "int8wo", "fp8dyn", "nf4"]
NO_FP8 = ["bf16", "int8wo", "nf4"]


def plan(free, cc, allowed=ALL, **kw):
    return plan_pipeline(
        KLEIN_4B, vram_free_mib=free, cc=cc, size_factors=KLEIN_FACTORS, allowed=allowed, **kw
    )


def test_marge_selon_resolution_et_tuiles():
    assert activation_margin_mib(1024, 1024) == 512 + 4400  # pic du VAE
    assert activation_margin_mib(1024, 1024, vae_tile=512) == 512 + 2048  # pic du débruitage
    # Au-delà d'une tuile, le VAE plafonne ; le débruitage continue de croître.
    assert activation_margin_mib(1536, 1536) == 512 + int(2048 * 2.25)
    assert activation_margin_mib(512, 512) < activation_margin_mib(1536, 1536)


def test_strategie_memoire():
    assert choose_memory_strategy(None, KLEIN_4B) == "cpu"
    assert choose_memory_strategy(20000, KLEIN_4B) == "gpu"
    assert choose_memory_strategy(10000, KLEIN_4B) == "offload"
    assert choose_memory_strategy(5000, KLEIN_4B) == "sequential"


def test_sans_gpu():
    p = plan(None, None)
    assert p.strategy == "cpu"
    assert set(p.formats.values()) == {"bf16"}


def test_blackwell_32go_fp8_natif_et_encodeur_pleine_precision():
    p = plan(30000, (12, 0))
    assert p.formats == {"text_encoder": "bf16", "transformer": "fp8dyn"}
    assert p.strategy == "gpu"


def test_blackwell_16go_quantifie_aussi_l_encodeur_pour_tout_garder_sur_gpu():
    p = plan(14500, (12, 0))
    assert p.formats == {"text_encoder": "int8wo", "transformer": "fp8dyn"}
    assert p.strategy == "gpu"
    assert p.vae_tile == 1024


def test_ampere_8go_petites_tuiles_et_un_composant_a_la_fois():
    p = plan(7500, (8, 6), allowed=NO_FP8)
    assert p.formats == {"text_encoder": "int8wo", "transformer": "int8wo"}
    assert p.strategy == "offload"
    assert p.vae_tile == 512


def test_ampere_24go_tout_en_bf16():
    p = plan(23000, (8, 6), allowed=NO_FP8)
    assert p.formats == {"text_encoder": "bf16", "transformer": "bf16"}
    assert p.strategy == "gpu"


def test_format_impose():
    p = plan(14500, (12, 0), forced={"transformer": "nf4"})
    assert p.formats["transformer"] == "nf4"


def test_encodeur_cpu_impose_libere_la_vram():
    p = plan(7500, (8, 6), allowed=NO_FP8, forced={"text_encoder": "cpu"})
    assert p.formats["text_encoder"] == "cpu"
    assert p.est_mib["text_encoder"] == 0
    # Le transformer INT8 tient seul sur le GPU : plus de va-et-vient.
    assert p.formats["transformer"] == "int8wo"
    assert p.strategy == "gpu"


def test_encodeur_cpu_ecarte_si_la_ram_manque():
    # Qwen3-8B tronqué : ~11 Go en BF16, donc ~22 Go en FP32 sur le CPU.
    big = {"text_encoder": 11095, "transformer": 17316, "vae": 160}
    kw = dict(vram_free_mib=7700, cc=(8, 6), size_factors=KLEIN_FACTORS, allowed=NO_FP8)
    assert plan_pipeline(big, ram_free_mib=50000, **kw).formats["text_encoder"] == "cpu"
    assert plan_pipeline(big, ram_free_mib=20000, **kw).formats["text_encoder"] != "cpu"


def test_encodeur_cpu_pas_choisi_quand_le_gpu_suffit():
    assert plan(7500, (8, 6), allowed=NO_FP8).formats["text_encoder"] != "cpu"
    assert plan(14500, (12, 0)).formats["text_encoder"] != "cpu"


def test_jamais_de_sequentiel_quantifie():
    p = plan(3000, (8, 6), allowed=NO_FP8)
    assert p.strategy == "sequential"
    assert set(p.formats.values()) == {"bf16"}

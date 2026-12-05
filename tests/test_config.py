from pathlib import Path

from fresque.config import load_config


def test_charge_exemple():
    cfg = load_config(Path(__file__).parent.parent / "config.example.yaml", environ={})
    assert cfg.coordinator.port == 8420
    assert cfg.workers[0].name == "local"
    assert cfg.workers[0].shared is False


def test_surcharge_env(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("models:\n  path: /a\n", encoding="utf-8")
    cfg = load_config(f, environ={"FRESQUE_COORDINATOR_PORT": "9000", "FRESQUE_MODELS_PATH": "/b"})
    assert cfg.coordinator.port == 9000
    assert cfg.models_path == Path("/b")
    assert cfg.workers == []

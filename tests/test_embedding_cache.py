import torch

from fresque.embedding_cache import EmbeddingCache, cache_key


def test_cle_depend_du_prompt_et_du_modele():
    a = cache_key(model="m", revision="r1", prompt="chat")
    assert a == cache_key(revision="r1", prompt="chat", model="m")
    assert a != cache_key(model="m", revision="r2", prompt="chat")
    assert a != cache_key(model="m", revision="r1", prompt="chien")


def test_persistance_sur_disque(tmp_path):
    t = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    EmbeddingCache(tmp_path).put("abc", t)
    got = EmbeddingCache(tmp_path).get("abc")  # nouvelle instance : lu depuis le disque
    assert torch.equal(got, t)


def test_lru_memoire_sans_disque():
    c = EmbeddingCache(None, max_memory_items=2)
    for k in "abc":
        c.put(k, torch.zeros(1))
    assert c.get("a") is None
    assert c.get("c") is not None

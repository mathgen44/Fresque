"""Lot d'images : une génération par image du lot, cadrage et analyse par image."""

from fastapi.testclient import TestClient
from test_phase4 import _app, _with_faces
from test_references import png
from test_workflow import basic

from fresque import nodes


def _upload(client, n, w=64, h=48):
    return client.post(f"/v1/uploads?name=p{n}.png",
                       content=png(w + 16 * n, h, color=(n, 2, 3))).json()["id"]


def _batch_workflow(ids, images=1):
    wf = basic(images=images)
    wf["nodes"]["b"] = {"type": "ImageBatch", "widgets": {"images": ids}}
    wf["nodes"]["3"]["inputs"]["reference_1"] = {"node": "b", "output": "image"}
    return wf


def test_lot_une_generation_par_image(tmp_path):
    with TestClient(_app(tmp_path)) as client:
        ids = [_upload(client, n, 512, 384) for n in range(3)]
        run = client.post("/v1/runs", json=_batch_workflow(ids + [ids[0]], images=2)).json()
        reqs = [client.get(f"/v1/jobs/{j}").json()["request"] for j in run["jobs"]]
        assert len(reqs) == 6  # 3 images (doublon ignoré) × 2
        assert [r["images"] for r in reqs] == [[i] for i in ids for _ in range(2)]
        # Même réglage pour chaque photo : mêmes graines, cadrage propre à chaque image.
        assert [r["seed"] for r in reqs] == [3, 4] * 3
        assert [r["width"] for r in reqs[::2]] == [512, 528, 544]
        view = client.get(f"/v1/runs/{run['id']}").json()
        assert view["nodes"]["b"]["total"] == 6 and view["nodes"]["b"]["done"] == 0


def test_lot_et_reference_du_visage(tmp_path):
    """Analyse des visages : chaque résultat est comparé à sa propre photo."""
    with TestClient(_app(tmp_path)) as client:
        ids = [_upload(client, n) for n in range(2)]
        wf = _with_faces()
        wf["nodes"]["b"] = {"type": "ImageBatch", "widgets": {"images": ids}}
        wf["nodes"]["3"]["inputs"]["reference_1"] = {"node": "b", "output": "image"}
        wf["nodes"]["6"]["inputs"]["reference"] = {"node": "b", "output": "image"}
        run = client.post("/v1/runs", json=wf).json()
        reqs = [client.get(f"/v1/jobs/{j}").json()["request"] for j in run["jobs"]]
        assert [(r["images"], r["face_reference"]) for r in reqs] == [([i], i) for i in ids]


def test_lot_vide_ou_double_refuse(tmp_path):
    with TestClient(_app(tmp_path)) as client:
        r = client.post("/v1/runs", json=_batch_workflow([]))
        assert r.status_code == 422 and "vide" in r.json()["detail"]
        assert r.json()["node"] == "b"
        ids = [_upload(client, n) for n in range(2)]
        wf = _batch_workflow(ids[:1])
        wf["nodes"]["b2"] = {"type": "ImageBatch", "widgets": {"images": ids[1:]}}
        wf["nodes"]["3"]["inputs"]["reference_2"] = {"node": "b2", "output": "image"}
        r = client.post("/v1/runs", json=wf)
        assert r.status_code == 422 and "un seul" in r.json()["detail"]
        many = [_upload(client, n) for n in range(16)]
        r = client.post("/v1/runs", json=_batch_workflow(many, images=64))
        assert r.status_code == 422 and "au plus 1000" in r.json()["detail"]


def test_schema_du_lot():
    spec = next(n for n in nodes.schema({"inputs": []})["nodes"] if n["type"] == "ImageBatch")
    assert spec["widgets"][0]["kind"] == "images" and spec["widgets"][0]["default"] == []
    assert spec["outputs"][0]["type"] == nodes.REFERENCE

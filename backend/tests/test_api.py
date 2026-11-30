from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfReader

from backend.config import ROOT, Settings
from backend.blob_storage import BlobStore
from backend.main import create_app
from backend.tests.test_blob_storage import MemoryBlob


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path))) as http:
        yield http


def upload(name="rocket.jpg"):
    return {"file": (name, (ROOT / "samples/rocket.jpg").read_bytes(), "application/octet-stream")}


def test_hosted_report_survives_restart_and_is_private_to_the_browser(tmp_path):
    origin = "https://veripixel-demo.vercel.app"
    config = Settings(data_dir=tmp_path, serverless=True, blob_configured=True)
    sdk = MemoryBlob()

    def hosted_app():
        return create_app(config, blob_store_factory=lambda workspace: BlobStore(sdk, workspace=workspace))

    with TestClient(hosted_app(), base_url=origin) as http:
        assert http.get("/healthz").is_success
        assert http.get("/api/health").is_success
        assert http.get("/api/history").json() == []
        assert not http.cookies
        assert http.post("/api/analyze", headers={"Origin": "https://other.example"},
                         files=upload()).status_code == 403
        created = http.post("/api/analyze", headers={"Origin": origin}, files=upload())
        assert created.is_success, created.text
        case_id = created.json()["id"]
        cookies = dict(http.cookies)
        assert "__Host-veripixel-workspace" in cookies
        assert "HttpOnly" in created.headers["set-cookie"]
        assert "Secure" in created.headers["set-cookie"]
    with TestClient(hosted_app(), base_url=origin, cookies=cookies) as http:
        assert http.get("/api/history").json()[0]["id"] == case_id
        report = http.get(f"/api/report/{case_id}")
        assert report.content.startswith(b"%PDF-")
        assert report.headers["cache-control"] == "private, no-store"
    with TestClient(hosted_app(), base_url=origin) as visitor:
        assert visitor.get("/api/history").json() == []
        assert visitor.get(f"/api/report/{case_id}").status_code == 404
        assert visitor.delete(f"/api/analysis/{case_id}").status_code == 404


def test_ai_training_label_recognizes_reexport_and_can_be_removed(client):
    original = client.post("/api/analyze", files=upload()).json()
    assert original["ai_training"] == {"label": None, "match": None}
    url = f"/api/analysis/{original['id']}"
    response = client.post(url + "/ai-training", data={"label": "real"})
    assert response.json() == {"label": "real", "match": None}
    with Image.open(ROOT / "samples/rocket.jpg") as source:
        encoded = BytesIO()
        source.save(encoded, format="JPEG", quality=80)
    reexport = client.post("/api/analyze", files={"file": ("export.jpg", encoded.getvalue())}).json()
    assert reexport["sha256"] != original["sha256"]
    assert reexport["ai_training"] == {"label": None, "match": "real"}
    assert client.post(url + "/ai-training", data={"label": "clear"}).is_success
    assert client.get(f"/api/analysis/{reexport['id']}").json()["ai_training"] == {"label": None, "match": None}


def test_ai_label_score_requires_pixel_evidence_and_clears_with_label(client, monkeypatch):
    from backend.forensic import ai_origin

    monkeypatch.setattr("backend.service.assess", lambda _: {
        "model": ai_origin.VIT_NAME, "score": .1, "status": "inconclusive", "message": "Limited evidence.",
    })
    monkeypatch.setattr(ai_origin, "MODEL_PATH", Path(__file__))
    case = client.post("/api/analyze", files=upload()).json()
    endpoint = f"/api/analysis/{case['id']}/ai-training"
    monkeypatch.setattr(ai_origin, "metaproof_score", lambda _: .3)
    assert "adjusted" not in client.post(endpoint, data={"label": "ai"}).json()
    monkeypatch.setattr(ai_origin, "metaproof_score", lambda _: .6)
    adjustment = client.post(endpoint, data={"label": "ai"}).json()["adjusted"]
    assert adjustment["score"] == pytest.approx(.289)
    assert adjustment["evidence"] == .6
    fetched = client.get(f"/api/analysis/{case['id']}").json()
    assert fetched["ai_origin"]["score"] == .1
    assert fetched["ai_training"]["adjusted"] == adjustment
    assert "adjusted" not in client.post(endpoint, data={"label": "real"}).json()
    assert "adjusted" not in client.post(endpoint, data={"label": "clear"}).json()


def test_case_lifecycle_and_restart(tmp_path):
    config = Settings(data_dir=tmp_path)
    original = upload("../untrusted/launch.jpg")
    content = original["file"][1]
    with TestClient(create_app(config)) as c:
        assert c.get("/api/history").json() == []
        result = c.post("/api/analyze", files=original, data={"quality": 87})
        assert result.status_code == 200, result.text
        case = result.json()
        assert case["sha256"] == sha256(content).hexdigest()
        assert case["filename"] == "launch.jpg"
        assert case["detectors"]["ela"]["parameters"]["quality"] == 87
        assert set(case["detectors"]) == {"sift", "orb", "ela", "noise", "dct"}
        assert sum(case["histogram"]) == case["width"] * case["height"]
        assert c.get(case["original_url"]).content == content
        for url in case["maps"].values():
            with Image.open(BytesIO(c.get(url).content)) as im:
                assert im.size == (case["width"], case["height"])
    with TestClient(create_app(config)) as c:
        case_url = f"/api/analysis/{case['id']}"
        assert c.get("/api/history").json()[0]["id"] == case["id"]
        assert c.get(case_url).json()["sha256"] == case["sha256"]
        assert "gps" not in c.get(case_url + "/metadata").json()
        doc = c.get(f"/api/report/{case['id']}")
        assert doc.status_code == 200 and doc.headers["content-type"] == "application/pdf"
        reader = PdfReader(BytesIO(doc.content))
        assert case["sha256"] in reader.pages[0].extract_text()
        assert c.delete(case_url).status_code == 204
        assert c.get(case["original_url"]).status_code == c.get(case_url).status_code == 404
        assert c.get("/api/history").json() == []


def test_upload_validation(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, max_bytes=1024, max_side=128, max_pixels=4096))) as c:
        assert c.post("/api/analyze", files=upload()).status_code == 413
        buf = BytesIO()
        Image.new("RGB", (100, 100)).save(buf, "PNG")
        assert c.post("/api/analyze", files={"file": ("x.jpg", buf.getvalue())}).status_code == 413
        assert c.post("/api/analyze", files={"file": ("fake.png", b"invalid")}).status_code == 422
        buf = BytesIO()
        Image.new("L", (16, 16)).save(buf, "GIF")
        assert c.post("/api/analyze", files={"file": ("fake.jpg", buf.getvalue())}).status_code == 415
        assert c.post("/api/analyze", files=upload(), data={"quality": 110}).status_code == 422
        assert c.get("/api/history").json() == []


def test_standalone_detectors_and_metadata(client):
    for path, keys in {"ela": {"ela"}, "noise": {"noise"}, "dct": {"dct"}, "copy-move": {"sift", "orb"}}.items():
        response = client.post(f"/api/{path}", files=upload())
        assert response.is_success
        assert set(response.json()["detectors"]) == keys
        assert all(response.json()["maps"][k].startswith("data:image/png;base64,") for k in keys)
    assert client.post("/api/metadata", files=upload()).json()["format"] == "JPEG"
    assert client.get("/api/history").json() == []


def test_simulated_edit_keeps_reference_and_comparison(client):
    response = client.post("/api/simulate", files=upload(), data={
        "mode": "copy_move", "x": 20, "y": 20, "w": 75, "h": 70, "dest_x": 225, "dest_y": 135, "quality": 90})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["parameters"]["mask_convention"] == "source-and-destination"
    assert result["metrics"]["iou"] is None or 0 <= result["metrics"]["iou"] <= 1
    for key in ("before_url", "truth_url", "comparison_url"):
        assert client.get(result[key]).headers["content-type"] == "image/png"
    assert client.post("/api/simulate", files=upload(), data={"mode": "splice"}).status_code == 422
    assert client.post("/api/simulate", files=upload(), data={"x": 10}).status_code == 422


def test_samples_settings_and_benchmark_job(client, monkeypatch):
    assert client.get("/api/health").json()["status"] == "ok"
    for sample in client.get("/api/samples").json():
        assert client.get(sample["url"]).status_code == 200
    weights = '{"ela": 0, "noise": 0, "dct": 0, "copy_move": 1}'
    case = client.post("/api/analyze", files=upload(), data={"weights": weights}).json()
    assert case["fusion"]["configured_weights"]["copy_move"] == 1
    assert client.get("/api/benchmark/latest").json() is None
    # Isolate the HTTP queue/persistence contract from the measured benchmark run.
    def small_job(output, *, profile, seed, train_models, progress):
        Path(output).mkdir(parents=True)
        (output / "records.csv").write_text("image,score\n", encoding="utf-8")
        progress(1, 1)
        return {"dataset": "test-fixture", "metrics": {}, "artifacts": ["records.csv"]}
    monkeypatch.setattr("backend.experiments.benchmark.run_benchmark", small_job)
    start = client.post("/api/benchmark", json={"profile": "quick"})
    assert start.status_code == 202
    job_id = start.json()["id"]
    deadline = monotonic() + 10
    while monotonic() < deadline:
        state = client.get(f"/api/benchmark/{job_id}").json()
        if state["status"] in ("failed", "completed"):
            break
        sleep(.02)
    assert state["status"] == "completed"
    assert client.get(state["downloads"]["records.csv"]).text.startswith("image,score")


def test_tampered_samples_preserve_verified_reference(client):
    catalog = client.get("/api/samples").json()
    tampered = [s for s in catalog if s["known_edit"] is not None]
    assert {s["known_edit"]["kind"] for s in tampered} == {"copy-move", "splice", "brightness"}
    for sample in tampered:
        reference = sample["known_edit"]
        image = client.get(sample["url"]).content
        original = client.get(reference["original_url"]).content
        assert image != original
        with Image.open(BytesIO(client.get(reference["mask_url"]).content)) as mask:
            assert mask.size == (sample["width"], sample["height"])
            assert mask.getextrema() == (0, 255)
        files = {"file": (sample["filename"], image)}
        result = client.post("/api/analyze", files=files, data={"sample_id": sample["id"]})
        assert result.status_code == 200, result.text
        case = result.json()
        assert case["known_edit"] == reference
        assert client.get(f"/api/analysis/{case['id']}").json()["known_edit"] == reference
    assert client.post("/api/analyze", files=upload(), data={"sample_id": "rocket-copy"}).status_code == 422

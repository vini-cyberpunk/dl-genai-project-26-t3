"""Smoke tests for FastAPI serving endpoints, CLI benchmarking, and verified evidence artifacts."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.api import create_app
from surfaceguard.cli.benchmark import main as benchmark_main
from surfaceguard.cli.evaluate import main as eval_main
from surfaceguard.constants import CLASSES, H, W
from surfaceguard.data.rle import validate_rle_string
from surfaceguard.inference.predictor import SurfaceGuardPredictor
from surfaceguard.models import UNet


def _png_bytes(gray_u8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(gray_u8, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def test_fastapi_unloaded_and_loaded_endpoints(
    tiny_unet: UNet, synthetic_strip_u8: np.ndarray
) -> None:
    unloaded_client = TestClient(create_app(predictor=None))
    r_health = unloaded_client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["model_loaded"] is False

    r_info = unloaded_client.get("/model-info")
    assert r_info.status_code == 200
    assert r_info.json()["model_loaded"] is False

    r_pred_503 = unloaded_client.post(
        "/predict",
        files={"file": ("strip.png", _png_bytes(synthetic_strip_u8), "image/png")},
    )
    assert r_pred_503.status_code == 503

    predictor = SurfaceGuardPredictor(
        model=tiny_unet,
        model_info={"arch": "UNet", "backbone": "none", "params_m": 0.03},
        device="cpu",
        default_infer_size=(64, 128),
    )
    client = TestClient(create_app(predictor=predictor))

    assert client.get("/health").json()["model_loaded"] is True
    info_json = client.get("/model-info").json()
    assert info_json["model_loaded"] is True
    assert info_json["arch"] == "UNet"

    r_pred = client.post(
        "/predict?infer_h=64&infer_w=128&use_tta=false",
        files={"file": ("strip.png", _png_bytes(synthetic_strip_u8), "image/png")},
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["image_height"] == H
    assert body["image_width"] == W
    assert body["latency_ms"] > 0.0
    assert len(body["predictions"]) == len(CLASSES)
    for item in body["predictions"]:
        validate_rle_string(item["mask_rle"], (H, W))

    r_bad = client.post(
        "/predict",
        files={"file": ("bad.png", b"not-an-image", "image/png")},
    )
    assert r_bad.status_code == 400


def test_benchmark_and_eval_cli_offline(tmp_path: Path) -> None:
    out_json = tmp_path / "serving_benchmark.json"
    exit_code = benchmark_main(
        [
            "--arch",
            "unet",
            "--infer-size",
            "64",
            "128",
            "--warmup",
            "1",
            "--runs",
            "2",
            "--device",
            "cpu",
            "--output",
            str(out_json),
        ]
    )
    assert exit_code == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["model"]["arch"] == "UNet"
    assert report["latency_ms"]["mean"] > 0.0
    assert report["throughput_img_per_s"] > 0.0

    # Submission verification CLI check
    sub_csv = tmp_path / "sub.csv"
    rows = [f"img0_{c},img0,{c},\" \"" for c in CLASSES]
    sub_csv.write_text("ID,image_id,defect_type,mask_rle\n" + "\n".join(rows) + "\n", encoding="utf-8")
    assert eval_main(["--submission", str(sub_csv), "--expected-rows", "4"]) == 0


def test_verified_evidence_artifacts_integrity() -> None:
    eda = json.loads(Path("artifacts/eda_summary.json").read_text(encoding="utf-8"))
    assert eda["unique_train_images"] == 11393
    assert eda["clean_images"] == 5516
    assert eda["clean_images_pct"] == 48.42
    assert eda["multi_defect_images"] == 1198
    assert eda["total_positive_masks"] == 7201
    assert eda["per_class_positive"] == {
        "defect_a": 1081,
        "defect_b": 313,
        "defect_c": 4100,
        "defect_d": 1707,
    }

    ledger = json.loads(Path("archive/v1/artifacts/experiments_ledger.json").read_text(encoding="utf-8"))
    stages = [entry["stage"] for entry in ledger["progression"]]
    assert stages[0] == "E0"
    assert stages[-1] == "50a / 52b"
    neg_ids = {item["id"] for item in ledger["negative_controls"]}
    assert neg_ids == {"E33a", "53a"}

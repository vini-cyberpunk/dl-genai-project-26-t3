"""Tests for URL-hashed checkpoint caching, weights_only safety, strict loading, and backbone detection."""

from __future__ import annotations

import io
import pickle
from pathlib import Path
from typing import Any

import pytest
import torch

import model as legacy_model_shim
from surfaceguard.inference.checkpoint import (
    cache_path_for_url,
    download_checkpoint,
    infer_arch_and_backbone,
    inspect_checkpoint_arch,
    load_best_model,
)
from surfaceguard.models import EdgeContrastPlusUNet, StripSCSEPlusUNet, UNet


class _FakeHTTPResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def test_url_hashed_checkpoint_caching_avoids_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def _fake_urlopen(req: Any, timeout: float = 120.0) -> _FakeHTTPResponse:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        calls.append(url)
        return _FakeHTTPResponse(b"ckpt-bytes-" + url.encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    url_a = "https://huggingface.co/user/repo-a/resolve/main/model.pt"
    url_b = "https://huggingface.co/user/repo-b/resolve/main/model.pt"

    p1 = download_checkpoint(url_a, cache_dir=tmp_path, min_bytes=10)
    p2 = download_checkpoint(url_b, cache_dir=tmp_path, min_bytes=10)
    assert p1 != p2
    assert Path(p1).read_bytes() != Path(p2).read_bytes()
    assert len(calls) == 2

    # Second download of url_a must hit the URL-hashed cache cleanly
    p1_cached = download_checkpoint(url_a, cache_dir=tmp_path, min_bytes=10)
    assert p1_cached == p1
    assert len(calls) == 2

    # Reject unsafe URL schemes and short/truncated payloads
    with pytest.raises(ValueError):
        download_checkpoint("file:///etc/passwd", cache_dir=tmp_path)
    with pytest.raises(ValueError):
        download_checkpoint("https://example.com/tiny.pt", cache_dir=tmp_path, min_bytes=10_000)

    # Confirm cache_path_for_url never returns a shared hardcoded path
    assert cache_path_for_url(url_a, tmp_path) != cache_path_for_url(url_b, tmp_path)


@pytest.mark.parametrize(
    "backbone",
    ["seresnext50_32x4d", "efficientnet_b4", "resnet50", "resnet34", "densenet201"],
)
def test_backbone_and_arch_auto_detection(backbone: str) -> None:
    base = StripSCSEPlusUNet(backbone_name=backbone, pretrained=False)
    arch_base, det_bb_base = inspect_checkpoint_arch(base.state_dict())
    assert arch_base == "strip_scse_plus_unet"
    assert det_bb_base == backbone

    edge = EdgeContrastPlusUNet(base_plus=base)
    arch_edge, det_bb_edge = inspect_checkpoint_arch(edge.state_dict())
    assert arch_edge == "edge_contrast_plus_unet"
    assert det_bb_edge == backbone

    is_edge, legacy_bb = infer_arch_and_backbone(edge.state_dict())
    assert is_edge is True
    assert legacy_bb == backbone


def test_strict_loading_and_weights_only_safety(tmp_path: Path) -> None:
    model = UNet(in_ch=1, out_ch=4, base=32)
    ckpt_path = tmp_path / "unet_ddp.pt"
    ddp_sd = {f"module.{k}": v for k, v in model.state_dict().items()}
    torch.save({"model": ddp_sd, "epoch": 5}, ckpt_path)

    loaded, info = load_best_model(ckpt_path, device="cpu", strict=True)
    assert info["arch"] == "UNet"
    assert info["missing_keys"] == 0
    assert info["unexpected_keys"] == 0
    assert isinstance(loaded, UNet)

    # Strict mismatch check: forcing wrong backbone or missing key must raise RuntimeError
    strip_model = StripSCSEPlusUNet(backbone_name="resnet34", pretrained=False)
    bad_ckpt = tmp_path / "strip_resnet34.pt"
    torch.save(strip_model.state_dict(), bad_ckpt)
    with pytest.raises(RuntimeError):
        load_best_model(bad_ckpt, backbone_override="resnet50", device="cpu", strict=True)

    # weights_only=True must block arbitrary pickle globals
    class _Exploit:
        def __reduce__(self) -> tuple[Any, tuple[str]]:
            return (eval, ("1+1",))

    unsafe_ckpt = tmp_path / "unsafe.pt"
    with unsafe_ckpt.open("wb") as f:
        pickle.dump({"model": _Exploit()}, f)

    with pytest.raises((RuntimeError, pickle.UnpicklingError, ValueError)):
        load_best_model(unsafe_ckpt, device="cpu")

    # Verify root model.py shim re-exports clean safe loader
    assert legacy_model_shim.load_best_model is load_best_model
    assert legacy_model_shim.download_checkpoint is download_checkpoint

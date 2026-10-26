"""scripts/check_gpu.py (CLAUDE.md B12): profile thresholds, profile table, YAML output and the no-CUDA exit."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from ropnet.config import ROOT


@pytest.fixture(scope="module")
def cg() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_gpu_script", ROOT / "scripts" / "check_gpu.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_choose_profile_thresholds(cg: ModuleType) -> None:
    # B12 on FREE VRAM: < 6 GB small, 6 to < 8 GB medium, >= 8 GB large
    assert cg.choose_profile(4.5) == "small"
    assert cg.choose_profile(5.99) == "small"
    assert cg.choose_profile(6.0) == "medium"
    assert cg.choose_profile(7.99) == "medium"
    assert cg.choose_profile(8.0) == "large"
    assert cg.choose_profile(23.5) == "large"


def test_profile_table_matches_b12(cg: ModuleType) -> None:
    p = cg.PROFILES
    assert p["small"]["severity"] == {"size": 384, "batch": 4, "accum": 6, "grad_ckpt": True}
    assert p["small"]["unet"] == {"size": 512, "batch": 2, "accum": 4}
    assert p["small"]["simclr"] == {"size": 224, "batch": 32, "backbone": "resnet18"}
    assert (p["medium"]["severity"]["size"], p["medium"]["severity"]["batch"], p["medium"]["severity"]["accum"]) == \
        (448, 8, 3)
    assert p["medium"]["unet"] == {"size": 640, "batch": 4, "accum": 2}
    assert (p["medium"]["simclr"]["size"], p["medium"]["simclr"]["batch"]) == (256, 64)
    assert (p["large"]["severity"]["size"], p["large"]["severity"]["batch"], p["large"]["severity"]["accum"]) == \
        (512, 12, 2)
    assert (p["large"]["unet"]["size"], p["large"]["unet"]["batch"]) == (768, 4)
    assert (p["large"]["simclr"]["size"], p["large"]["simclr"]["batch"]) == (256, 128)
    assert all(p[k]["disc_ridge"]["size"] == 512 for k in p)


def _info(cuda: bool, free: float | None = None) -> dict:
    return {"cuda_available": cuda, "torch": "x", "cuda_runtime": "12.8" if cuda else None, "cudnn": None,
            "name": "Fake GPU" if cuda else None, "total_vram_gb": 8.0 if cuda else None, "free_vram_gb": free,
            "driver": "999", "cuda_driver": "13.0", "compute_capability": "12.0", "temperature_c": 50.0}


def test_no_cuda_exits_nonzero_unless_allow_cpu(cg: ModuleType, monkeypatch: pytest.MonkeyPatch,
                                                 tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setattr(cg, "gpu_info", lambda: _info(False))
    out = tmp_path / "gpu_profile.yaml"
    assert cg.main(["--out", str(out)]) == 1
    assert "CUDA is not available" in capsys.readouterr().err
    assert not out.exists()
    assert cg.main(["--out", str(out), "--allow-cpu"]) == 0
    doc = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert doc["profile"] == "small" and doc["device"] == "cpu"
    assert doc["severity"]["size"] == 384 and doc["speed_test"]["skipped"]


def test_writes_medium_profile_from_free_vram(cg: ModuleType, monkeypatch: pytest.MonkeyPatch,
                                              tmp_path: Path) -> None:
    monkeypatch.setattr(cg, "gpu_info", lambda: _info(True, 7.1))
    out = tmp_path / "gpu_profile.yaml"
    assert cg.main(["--out", str(out), "--no-speed-test"]) == 0
    doc = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert doc["profile"] == "medium" and doc["device"] == "cuda"
    assert doc["severity"] == {"size": 448, "batch": 8, "accum": 3, "grad_ckpt": False}
    assert doc["unet"]["size"] == 640 and doc["disc_ridge"]["size"] == 512 and doc["simclr"]["size"] == 256
    assert doc["amp"]["channels_last"] is False
    assert doc["selection"]["free_vram_gb"] == 7.1 and set(doc["table"]) == {"small", "medium", "large"}


def test_oom_in_speed_test_falls_back_to_smaller_profile(cg: ModuleType, monkeypatch: pytest.MonkeyPatch,
                                                         tmp_path: Path) -> None:
    import torch

    monkeypatch.setattr(cg, "gpu_info", lambda: _info(True, 9.0))
    calls: list[int] = []

    def fake_speed(profile: dict, seconds: float) -> dict:
        calls.append(profile["severity"]["batch"])
        if profile["severity"]["batch"] > 8:
            raise torch.cuda.OutOfMemoryError("fake")
        r = {"img_per_s": 100.0, "batch": 8, "size": 448, "crop": 384, "peak_mem_gb": 5.0,
             "est_sec_per_epoch": {"2000": 20.0, "8000": 80.0}}
        return {"severity": dict(r), "unet": dict(r)}

    monkeypatch.setattr(cg, "speed_test", fake_speed)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    out = tmp_path / "p.yaml"
    assert cg.main(["--out", str(out), "--seconds", "1"]) == 0
    doc = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert calls == [12, 8]  # large (batch 12) ran out of memory -> medium
    assert doc["profile"] == "medium" and doc["selection"]["downgraded_from"] == ["large"]
    assert doc["speed_test"]["severity"]["est_sec_per_epoch"]["8000"] == 80.0

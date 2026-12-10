"""Tests for scripts/check_human_steps.py (CLAUDE.md B1, manual setup steps H1-H6).

Everything runs against temporary directories: a fake HOME (for ~/.kaggle/kaggle.json), a fake repository
root (data/raw/..., models/pretrained, configs/gpu_profile.yaml) and injected probes for nvidia-smi, torch
and the Kaggle CLI. The real data/raw is never read.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "check_human_steps.py"


def _load() -> ModuleType:
    name = "rop_check_human_steps_under_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


hs = _load()

GPU_OK = {"ok": True, "name": "NVIDIA GeForce RTX 5060 Laptop GPU", "driver": "580.00", "memory_mib": 8151}
GPU_MISSING = {"ok": False, "error": "nvidia-smi not found on PATH (NVIDIA driver not installed?)"}
TORCH_OK = {"torch": "2.11.0+cu128", "cuda": "12.8", "cuda_available": True, "device": "RTX 5060",
            "capability": [12, 0], "kernel_ok": True}
TORCH_CPU = {"torch": "2.11.0+cpu", "cuda": None, "cuda_available": False}


def touch_images(folder: Path, names: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"\x89PNG fake")


@pytest.fixture()
def dirs(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "repo with spaces"
    home = tmp_path / "home"
    root.mkdir()
    home.mkdir()
    return root, home


def by_id(results: list, step_id: str):
    return next(r for r in results if r.id == step_id)


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def test_count_images_counts_only_image_extensions_and_respects_cap(tmp_path: Path) -> None:
    # 3 images (.png, .JPG upper case, nested .tif) + 1 .txt + 1 .zip -> 3
    touch_images(tmp_path / "a", ["x.png", "y.JPG"])
    touch_images(tmp_path / "a" / "nested", ["z.tif"])
    (tmp_path / "a" / "notes.txt").write_text("not an image")
    (tmp_path / "a" / "archive.zip").write_bytes(b"PK")
    assert hs.count_images(tmp_path / "a") == 3
    assert hs.count_images(tmp_path / "a", cap=2) == 2
    assert hs.count_images(tmp_path / "missing") == 0


# --------------------------------------------------------------------------------------------
# H1 Kaggle
# --------------------------------------------------------------------------------------------
def test_h1_missing_kaggle_json(dirs) -> None:
    _, home = dirs
    r = hs.check_h1(home, {}, online=False, kaggle_probe=None)
    assert (r.id, r.done, r.status, r.optional) == ("H1", False, "not done", False)
    assert "~/.kaggle/kaggle.json not found" in r.detail
    assert "kaggle.json" in r.action


def test_h1_valid_kaggle_json_never_leaks_the_key(dirs) -> None:
    _, home = dirs
    (home / ".kaggle").mkdir()
    (home / ".kaggle" / "kaggle.json").write_text(json.dumps({"username": "someone", "key": "SECRET123"}))
    r = hs.check_h1(home, {}, online=False, kaggle_probe=None)
    assert r.done and r.status == "done"
    assert "username and key present" in r.detail
    dumped = json.dumps(hs.to_report([r])) + hs.format_table([r])
    assert "SECRET123" not in dumped


def test_h1_invalid_json_is_not_done(dirs) -> None:
    _, home = dirs
    (home / ".kaggle").mkdir()
    (home / ".kaggle" / "kaggle.json").write_text("{not json")
    r = hs.check_h1(home, {}, online=False, kaggle_probe=None)
    assert not r.done and "not valid JSON" in r.detail


def test_h1_environment_variables_and_config_dir(dirs, tmp_path: Path) -> None:
    _, home = dirs
    r = hs.check_h1(home, {"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k"}, online=False, kaggle_probe=None)
    assert r.done and "environment variables" in r.detail
    cfg = tmp_path / "kcfg"
    cfg.mkdir()
    (cfg / "kaggle.json").write_text(json.dumps({"username": "u", "key": "k"}))
    r2 = hs.check_h1(home, {"KAGGLE_CONFIG_DIR": str(cfg)}, online=False, kaggle_probe=None)
    assert r2.done


def test_h1_online_probe_failure_makes_it_partial(dirs) -> None:
    _, home = dirs
    (home / ".kaggle").mkdir()
    (home / ".kaggle" / "kaggle.json").write_text(json.dumps({"username": "u", "key": "k"}))
    calls: list[list[str]] = []

    def probe(args):
        calls.append(list(args))
        return False, "403 - Forbidden"

    r = hs.check_h1(home, {}, online=True, kaggle_probe=probe)
    assert (r.done, r.status) == (False, "partial")
    assert "403" in r.detail and r.info["online"] is False
    assert calls == [["datasets", "files", hs.CZECH_KAGGLE_REF]]

    r_ok = hs.check_h1(home, {}, online=True, kaggle_probe=lambda a: (True, "ok"))
    assert r_ok.done and "reachable" in r_ok.detail


# --------------------------------------------------------------------------------------------
# H2 APTOS
# --------------------------------------------------------------------------------------------
def test_h2_aptos(dirs) -> None:
    root, _ = dirs
    r = hs.check_h2(root, online=False, kaggle_probe=None)
    assert (r.done, r.optional, r.status) == (False, True, "not done")
    assert "--online" in r.detail

    r_online = hs.check_h2(root, online=True, kaggle_probe=lambda a: (True, "train.csv"))
    assert r_online.done and "accessible" in r_online.detail

    r_denied = hs.check_h2(root, online=True, kaggle_probe=lambda a: (False, "403 rules not accepted"))
    assert not r_denied.done and "403" in r_denied.detail

    touch_images(root / "data" / "raw" / "adult" / "aptos" / "train_images", ["a.png", "b.png"])
    r_files = hs.check_h2(root, online=False, kaggle_probe=None)
    assert r_files.done and r_files.info["images"] == 2


# --------------------------------------------------------------------------------------------
# H3 DRIVE (official vs mirror)
# --------------------------------------------------------------------------------------------
def test_h3_drive_missing_reports_last_download_error(dirs) -> None:
    root, _ = dirs
    drive = root / "data" / "raw" / "adult" / "drive"
    drive.mkdir(parents=True)
    (drive / "_download.json").write_text(json.dumps({"ok": False, "error": "401 Unauthorized"}))
    r = hs.check_h3(root)
    assert (r.done, r.status) == (False, "not done")
    assert "401 Unauthorized" in r.detail


def test_h3_drive_official_human_provided(dirs) -> None:
    root, _ = dirs
    drive = root / "data" / "raw" / "adult" / "drive"
    touch_images(drive / "training" / "images", ["21_training.tif", "22_training.tif"])
    (drive / "_download.json").write_text(json.dumps({"ok": True, "files": ["(human-provided)"]}))
    r = hs.check_h3(root)
    assert r.done and r.info["source"] == "official" and r.info["images"] == 2
    assert "official" in r.detail


def test_h3_drive_mirror(dirs) -> None:
    root, _ = dirs
    drive = root / "data" / "raw" / "adult" / "drive"
    (drive / "archives").mkdir(parents=True)
    touch_images(drive / "extracted" / "DRIVE" / "training" / "images", ["21_training.tif"])
    (drive / "_download.json").write_text(json.dumps(
        {"ok": True, "files": ["data/raw/adult/drive/archives/drive.zip"]}))
    r = hs.check_h3(root)
    assert (r.done, r.status) == (False, "partial") and r.info["source"] == "mirror"
    assert "public mirror" in r.detail and "official registration not done" in r.detail
    assert "PARTIAL" in hs.format_table([r]) and "H3:" in hs.format_table([r])


def test_h3_drive_archives_marker_wins_over_human_provided(dirs) -> None:
    root, _ = dirs
    drive = root / "data" / "raw" / "adult" / "drive"
    (drive / "archives").mkdir(parents=True)
    touch_images(drive / "training" / "images", ["21_training.tif"])
    (drive / "_download.json").write_text(json.dumps({"ok": True, "files": ["(human-provided)"]}))
    r = hs.check_h3(root)
    assert (r.done, r.status, r.info["source"]) == (False, "partial", "mirror")


def test_h3_drive_official_without_status_file(dirs) -> None:
    root, _ = dirs
    touch_images(root / "data" / "raw" / "adult" / "drive" / "training" / "images", ["21_training.tif"])
    r = hs.check_h3(root)
    assert (r.done, r.status, r.info["source"]) == (True, "done", "official")


# --------------------------------------------------------------------------------------------
# H4 RETFound, H5 Macretina
# --------------------------------------------------------------------------------------------
def test_h4_retfound(dirs, tmp_path: Path) -> None:
    root, _ = dirs
    r = hs.check_h4(root, {})
    assert not r.done and r.optional

    pre = root / "models" / "pretrained"
    pre.mkdir(parents=True)
    (pre / "other.pth").write_bytes(b"x")
    assert not hs.check_h4(root, {}).done  # only RETFound*.pth counts
    (pre / "RETFound_cfp_weights.pth").write_bytes(b"x" * 10)
    r2 = hs.check_h4(root, {})
    assert r2.done and "RETFound_cfp_weights.pth" in r2.detail

    w = tmp_path / "weights.pth"
    w.write_bytes(b"x")
    assert hs.check_h4(root, {"RETFOUND_WEIGHTS": str(w)}).done
    r_missing = hs.check_h4(root, {"RETFOUND_WEIGHTS": str(tmp_path / "nope.pth")})
    assert not r_missing.done and "not found" in r_missing.detail


def test_h5_macretina(dirs) -> None:
    root, _ = dirs
    assert not hs.check_h5(root).done
    touch_images(root / "data" / "raw" / "macretina", ["1.jpg"])
    r = hs.check_h5(root)
    assert r.done and r.info["images"] == 1 and r.optional


# --------------------------------------------------------------------------------------------
# H6 GPU
# --------------------------------------------------------------------------------------------
def test_h6_gpu_states(dirs) -> None:
    root, _ = dirs
    r = hs.check_h6(root, GPU_MISSING, None)
    assert (r.done, r.status) == (False, "not done")
    assert "torch check skipped" in r.detail and "gpu_profile.yaml missing" in r.detail

    r_cpu = hs.check_h6(root, GPU_OK, TORCH_CPU)
    assert (r_cpu.done, r_cpu.status) == (False, "partial")
    assert "is_available() is False" in r_cpu.detail

    (root / "configs").mkdir()
    (root / "configs" / "gpu_profile.yaml").write_text("profile: medium\n")
    r_ok = hs.check_h6(root, GPU_OK, TORCH_OK)
    assert (r_ok.id, r_ok.done, r_ok.status) == ("H6", True, "done")
    assert "CUDA works" in r_ok.detail and "8151 MiB" in r_ok.detail

    bad_kernel = dict(TORCH_OK, kernel_ok=False, error="no kernel image is available")
    r_bad = hs.check_h6(root, GPU_OK, bad_kernel)
    assert not r_bad.done and "kernel test failed" in r_bad.detail

    r_noimport = hs.check_h6(root, GPU_OK, {"error": "ModuleNotFoundError: No module named 'torch'"})
    assert not r_noimport.done and "not importable" in r_noimport.detail


# --------------------------------------------------------------------------------------------
# run_checks / report / CLI
# --------------------------------------------------------------------------------------------
def test_run_checks_order_and_optional_flags(dirs) -> None:
    root, home = dirs
    results = hs.run_checks(root=root, home=home, env={}, nvidia_probe=lambda: GPU_MISSING,
                            torch_probe=lambda: TORCH_CPU)
    assert [r.id for r in results] == ["H1", "H2", "H3", "H4", "H5", "H6"]
    assert [r.optional for r in results] == [False, True, False, True, True, False]
    report = hs.to_report(results)
    assert report["required_done"] is False and report["all_done"] is False
    assert len(report["steps"]) == 6
    table = hs.format_table(results)
    assert "Next actions:" in table
    for sid in ("H1", "H2", "H3", "H4", "H5", "H6"):
        assert sid in table


def _complete_required(root: Path, home: Path) -> None:
    (home / ".kaggle").mkdir()
    (home / ".kaggle" / "kaggle.json").write_text(json.dumps({"username": "u", "key": "k"}))
    touch_images(root / "data" / "raw" / "adult" / "drive" / "training" / "images", ["21_training.tif"])
    (root / "configs").mkdir()
    (root / "configs" / "gpu_profile.yaml").write_text("profile: medium\n")


@pytest.fixture()
def cli_env(dirs, monkeypatch: pytest.MonkeyPatch):
    root, home = dirs
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for var in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_CONFIG_DIR", "RETFOUND_WEIGHTS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(hs.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(hs, "probe_nvidia_smi", lambda: GPU_OK)
    monkeypatch.setattr(hs, "make_torch_probe", lambda root: (lambda: TORCH_OK))
    return root, home


def test_cli_json_writes_report_and_exits_zero(cli_env, capsys) -> None:
    root, _ = cli_env
    rc = hs.main(["--root", str(root), "--json"])
    assert rc == 0  # informational: not done is still exit 0
    out = json.loads(capsys.readouterr().out)
    assert [s["id"] for s in out["steps"]] == ["H1", "H2", "H3", "H4", "H5", "H6"]
    written = json.loads((root / "data" / "interim" / "human_steps.json").read_text(encoding="utf-8"))
    assert written["steps"] == out["steps"]
    assert written["required_done"] is False


def test_cli_strict_exit_codes(cli_env, capsys) -> None:
    root, home = cli_env
    assert hs.main(["--root", str(root), "--strict", "--no-write"]) == 1
    assert not (root / "data" / "interim" / "human_steps.json").exists()
    _complete_required(root, home)
    assert hs.main(["--root", str(root), "--strict", "--no-write"]) == 0
    table = capsys.readouterr().out
    assert "Manual setup steps (CLAUDE.md B1)" in table
    # Optional steps (H2, H4, H5) are still listed as next actions but do not fail --strict.
    assert "H4 (optional)" in table


def test_cli_table_to_custom_out(cli_env, capsys, tmp_path: Path) -> None:
    root, _ = cli_env
    out = tmp_path / "custom" / "steps.json"
    assert hs.main(["--root", str(root), "--out", str(out), "--no-torch"]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    h6 = next(s for s in data["steps"] if s["id"] == "H6")
    assert h6["info"]["torch"] is None and h6["done"] is False
    assert "Report written to" in capsys.readouterr().out

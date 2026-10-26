"""ONNX export (opset 17, dynamic batch, exact I/O names) and onnxruntime equivalence; release bundle
(docs/INTERFACES.md sections 3, 4, 6)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import yaml

from ropnet.config import DISCLAIMER, ROOT
from ropnet.models.severity import SEVERITY_OUTPUT_NAMES, SeverityNet
from ropnet.models.unet import build_unet
from ropnet.train.common import make_checkpoint
from ropnet.train.export import ATOL, OPSET, build_release, export_severity, export_unet, model_version, sha256_file


def test_export_severity_matches_pytorch(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = SeverityNet("efficientnet_b3", pretrained=False).eval()
    res = export_severity(model, tmp_path / "severity.onnx", size=64)
    v = res["verification"]
    assert v["ok"], v
    assert v["input_names"] == ["image"] and v["output_names"] == list(SEVERITY_OUTPUT_NAMES)
    assert v["batch"] == 3  # verified with a different batch size than the export dummy (2): dynamic axis
    assert v["output_shapes"] == {"plus_logits": [3, 2], "rop_logit": [3, 1], "stage_logits": [3, 3],
                                  "embedding": [3, 256], "cam": [3, 2, 2]}
    assert max(v["max_abs_diff"].values()) < ATOL
    m = onnx.load(str(tmp_path / "severity.onnx"))
    assert any(o.version == OPSET for o in m.opset_import if o.domain in ("", "ai.onnx"))
    assert m.graph.input[0].type.tensor_type.shape.dim[0].dim_param  # symbolic batch dimension
    sess = ort.InferenceSession(str(tmp_path / "severity.onnx"), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": np.random.default_rng(0).normal(size=(1, 3, 64, 64)).astype(np.float32)})
    assert out[4].min() >= 0.0  # cam = relu(...)
    assert json.loads((tmp_path / "severity.verify.json").read_text(encoding="utf-8"))["verification"]["ok"]


def test_export_unet_matches_pytorch(tmp_path: Path) -> None:
    torch.manual_seed(0)
    net = build_unet("efficientnet-b3", in_channels=4, encoder_weights=None).eval()
    res = export_unet(net, tmp_path / "vessel.onnx", task="vessel", size=64)
    v = res["verification"]
    assert v["ok"], v
    assert v["output_names"] == ["prob"] and v["output_shapes"] == {"prob": [3, 1, 64, 64]}
    sess = ort.InferenceSession(str(tmp_path / "vessel.onnx"), providers=["CPUExecutionProvider"])
    p = sess.run(None, {"image": np.zeros((2, 4, 64, 64), np.float32)})[0]
    assert p.shape == (2, 1, 64, 64) and 0.0 <= p.min() and p.max() <= 1.0
    with pytest.raises(ValueError):
        export_unet(net, tmp_path / "bad.onnx", task="vessel", size=60)  # not divisible by 32


def _fake_run(run_dir: Path, model: torch.nn.Module, cfg: dict, model_config: dict) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(make_checkpoint(model, None, None, None, 0, 0.5, model_config=model_config), run_dir / "best.pt")
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh)
    return run_dir


def test_build_release_and_cli(tmp_path: Path) -> None:
    torch.manual_seed(0)
    sev = SeverityNet("efficientnet_b3", pretrained=False)
    sev_dir = _fake_run(tmp_path / "runs" / "sev", sev, {"train": {"size": 64}, "model": {"backbone": "efficientnet_b3"}},
                        sev.config)
    (sev_dir / "calibration.json").write_text(json.dumps({"temperature": 1.3, "fitted_on": "val"}), encoding="utf-8")
    runs = {}
    for task, ch, size in (("vessel", 4, 64), ("disc", 3, 32), ("ridge", 3, 32)):
        net = build_unet("resnet18", in_channels=ch, encoder_weights=None)
        runs[task] = _fake_run(tmp_path / "runs" / task, net, {"task": task, "train": {"size": size}},
                               {"task": task, "encoder": "resnet18", "in_channels": ch, "size": size})
    out = tmp_path / "release"
    rel = build_release(out, severity=sev_dir, vessel=runs["vessel"], disc=runs["disc"], ridge=runs["ridge"],
                        date="2026.10.26")
    assert rel["model_version"] == "severity-effb3-2026.10.26" == model_version("efficientnet_b3", "2026.10.26")
    assert (rel["severity_size"], rel["seg_size"], rel["disc_ridge_size"]) == (64, 64, 32)
    for name in ("severity.onnx", "vessel.onnx", "disc.onnx", "ridge.onnx", "calibration.json"):
        assert (out / name).exists()
        assert rel["files"][name]["sha256"] == sha256_file(out / name)
    assert json.loads((out / "calibration.json").read_text(encoding="utf-8"))["temperature"] == 1.3
    assert all(v["ok"] for v in rel["verification"].values())
    on_disk = json.loads((out / "release.json").read_text(encoding="utf-8"))
    assert on_disk["disclaimer"] == DISCLAIMER and on_disk["opset"] == OPSET

    # scripts/export_onnx.py: re-export only the vessel model; the other files are kept and listed
    spec = importlib.util.spec_from_file_location("export_onnx_script", ROOT / "scripts" / "export_onnx.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    assert mod.main(["--vessel", str(runs["vessel"]), "--out", str(out)]) == 0
    rel2 = json.loads((out / "release.json").read_text(encoding="utf-8"))
    assert rel2["model_version"] == "severity-effb3-2026.10.26" and "severity.onnx" in rel2["files"]


def test_release_without_severity_is_stub(tmp_path: Path) -> None:
    net = build_unet("resnet18", in_channels=3, encoder_weights=None)
    run = _fake_run(tmp_path / "disc", net, {"task": "disc", "train": {"size": 32}},
                    {"task": "disc", "encoder": "resnet18", "in_channels": 3, "size": 32})
    rel = build_release(tmp_path / "rel", disc=run)
    assert rel["model_version"] == "STUB" and rel["severity_size"] is None and rel["disc_ridge_size"] == 32
    with pytest.raises(ValueError, match="input channels"):
        export_unet(run, tmp_path / "x.onnx", task="vessel")

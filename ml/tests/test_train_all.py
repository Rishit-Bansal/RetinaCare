"""scripts/train_all.py queue rules: S2 gating on RETFound weights and stale SimCLR runs after new adult data."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "train_all.py"


@pytest.fixture()
def ta(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("train_all_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "RUNS", tmp_path / "runs")
    return mod


def _done(runs: Path, name: str, card: dict | None = None) -> None:
    d = runs / name
    d.mkdir(parents=True)
    (d / "DONE").write_text("ok")
    if card is not None:
        (d / "model_card.json").write_text(json.dumps(card))


def test_simclr_stale_when_new_adult_dataset(ta):
    _done(ta.RUNS, "simclr_ex_x", {"data": {"n_images": {"fives": 10, "czech": 5}}})
    run = {"name": "simclr_ex_x", "kind": "simclr", "args": {}}
    assert ta.stale_reason(run, {"fives"}) is None
    assert "aptos" in ta.stale_reason(run, {"fives", "aptos"})
    assert ta.stale_reason({"name": "other", "kind": "severity", "args": {}}, {"aptos"}) is None


def test_init_run_and_supersede(ta):
    assert ta.init_run({"args": {"init": "simclr:models/runs/simclr_ex_x/backbone.pt"}}) == "simclr_ex_x"
    assert ta.init_run({"args": {"init": "imagenet"}}) is None
    _done(ta.RUNS, "simclr_ex_x", {})
    dst = ta.supersede("simclr_ex_x")
    assert not (ta.RUNS / "simclr_ex_x").exists() and (dst / "DONE").exists() and dst.parent.name == "_superseded"


def test_retfound_placeholder_substituted(ta):
    run = {"name": "s2", "kind": "severity", "requires": "retfound",
           "args": {"init": "weights:{retfound}", "holdout": "czech"}}
    out = ta.with_retfound(run, str(ta.ROOT / "models" / "pretrained" / "RETFound_mae_natureCFP.pth"))
    assert out["args"]["init"] == "weights:models/pretrained/RETFound_mae_natureCFP.pth"
    assert run["args"]["init"] == "weights:{retfound}"  # original untouched


def test_missing_inputs_understands_weights_prefix(ta):
    assert ta.missing_inputs({"args": {"init": "imagenet"}}) == []
    miss = ta.missing_inputs({"args": {"init": "weights:models/pretrained/nope.pth"}})
    assert miss == ["models/pretrained/nope.pth"]

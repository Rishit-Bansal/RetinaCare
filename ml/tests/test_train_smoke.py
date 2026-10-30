"""End-to-end smoke tests on synthetic fundus-like images (tmp dir only; never data/raw):

* train_severity: 1 epoch at 64 px (random init, CPU) -> every output file of a run, DONE skip;
* train_seg: vessel adult -> adult2infant (init from adult) -> Frangi pseudo-labels -> pseudo stage, infant, disc.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest

from conftest import manifest_row, synthetic_fundus, write_image
from ropnet.config import DISCLAIMER
from ropnet.data.manifest import save_manifest
from ropnet.data.splits import make_base_splits, save_base_splits

COMMON = ["--device", "cpu", "--num-workers", "0"]


def _fundus_and_vessels(seed: int, h: int = 120, w: int = 150) -> tuple[np.ndarray, np.ndarray]:
    img = synthetic_fundus(h, w, seed=seed)
    plain = synthetic_fundus(h, w, seed=seed, vessels=False)
    mask = (np.abs(img.astype(int) - plain.astype(int)).sum(axis=2) > 30).astype(np.uint8) * 255
    return img, mask


@pytest.fixture(scope="module")
def synth(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("synthdata")
    rows: list[dict[str, Any]] = []
    k = 0

    def add(dataset: str, local: str, patient: str, mask_kind: str | None = None, **kw: Any) -> None:
        nonlocal k
        img, vmask = _fundus_and_vessels(k)
        k += 1
        rel = f"raw/{dataset}/{local}.png"
        write_image(root / rel, img)
        extra: dict[str, Any] = {}
        if mask_kind == "vessel":
            mrel = f"raw/{dataset}/{local}_vessel.png"
            write_image(root / mrel, vmask)
            extra = {"has_vessel_mask": True, "vessel_mask_path": mrel}
        elif mask_kind == "disc":
            d = np.zeros(img.shape[:2], np.uint8)
            cv2.circle(d, (90, 60), 9, 255, -1)
            mrel = f"raw/{dataset}/{local}_disc.png"
            write_image(root / mrel, d)
            extra = {"has_disc_mask": True, "disc_mask_path": mrel}
        rows.append(manifest_row(image_id=f"{dataset}/{local}", path=rel, dataset=dataset,
                                 patient_id=f"{dataset}/{patient}", **extra, **kw))

    for b in range(6):  # FARFUM-RoP: soft grader shares + majority vote
        for j in range(2):
            lab = (b + j) % 3
            soft = [0.0, 0.0, 0.0]
            soft[lab] = 2 / 3
            soft[(lab + 1) % 3] = 1 / 3
            add("farfum", f"p{b}_{j}", f"p{b}", plus_label=lab, plus_soft=soft, n_graders=3,
                rop_label=1 if lab > 0 else -1, camera="retcam_shuttle",
                extra={"votes": [lab, lab, (lab + 1) % 3], "majority_vote": lab, "consensus": lab})
    for b in range(6):  # Czech: plus 0 / 2, stage, three cameras
        for j in range(2):
            stage = (b + j) % 4
            add("czech", f"b{b}_{j}", f"b{b}", plus_label=2 if b == 0 else 0, rop_label=int(stage > 0),
                stage_label=stage, camera=["retcam3", "phoenix_icon", "retcam_envision"][b % 3])
    for b in range(4):  # HVDROPDB classification
        add("hvdropdb", f"cls/{b}", f"g{b}", subset="cls", rop_label=b % 2, camera="retcam" if b % 2 else "neo")
    for b in range(4):  # SZEH (held out as the external dataset)
        add("szeh", f"s{b}", f"s{b}", rop_label=int(b > 0), stage_label=b % 4)
    for b in range(8):  # HVDROPDB vessel masks (80/20 hold-out inside train_seg)
        add("hvdropdb", f"vessel_seg/{b}", f"v{b}", mask_kind="vessel", subset="vessel_seg",
            camera="retcam" if b % 2 else "neo")
    for b in range(6):  # HVDROPDB disc masks
        add("hvdropdb", f"disc_seg/{b}", f"d{b}", mask_kind="disc", subset="disc_seg",
            camera="retcam" if b % 2 else "neo")
    for b in range(4):  # adult vessel masks (labels always -1)
        add("drive", f"a{b}", f"a{b}", mask_kind="vessel", domain="adult")
    df = pd.DataFrame(rows)
    manifest = root / "manifest.parquet"
    save_manifest(df, manifest)
    splits = root / "splits_base.parquet"
    save_base_splits(make_base_splits(df), splits)
    return {"root": root, "manifest": manifest, "splits": splits, "runs": root / "runs", "cache": root / "cache",
            "df": df}


def _data_args(s: dict[str, Any]) -> list[str]:
    return ["--manifest", str(s["manifest"]), "--splits", str(s["splits"]), "--runs-root", str(s["runs"]),
            "--cache-root", str(s["cache"]), "--data-root", str(s["root"])] + COMMON


def test_train_severity_smoke(synth: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from ropnet.train import train_severity

    monkeypatch.setenv("ROPNET_MLFLOW", "0")
    args = ["--config", "configs/severity.yaml", "--holdout", "szeh", "--init", "none", "--run-name", "smoke_sev",
            "--epochs", "1", *_data_args(synth), "--set", "train.size=64", "train.batch=4", "train.accum=1",
            "train.samples_per_epoch=16", "eval.batch=8", "mlflow.enabled=false", "train.grad_ckpt=false"]
    assert train_severity.main(args) == 0
    run = synth["runs"] / "smoke_sev"
    for name in ("best.pt", "last.pt", "config.yaml", "metrics.json", "model_card.json", "calibration.json", "DONE",
                 "train_preds.parquet", "val_preds.parquet", "test_preds.parquet", "external_preds.parquet",
                 "external_embeddings.npy", "val_embeddings.npy"):
        assert (run / name).exists(), name
    ext = pd.read_parquet(run / "external_preds.parquet")
    assert set(ext["dataset"]) == {"szeh"}  # the held-out dataset is only ever 'external'
    emb = np.load(run / "external_embeddings.npy")
    assert emb.shape == (len(ext), 256)
    for col in ("image_id", "camera", "patient_id", "plus_logit0", "plus_logit1", "p_normal", "p_plus_cal", "vsi",
                "vsi_raw", "rop_prob", "stage_p0", "plus_soft"):
        assert col in ext.columns, col
    probs = ext[["p_normal_cal", "p_preplus_cal", "p_plus_cal"]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert ((ext["vsi"] >= 1) & (ext["vsi"] <= 9)).all()
    train = pd.read_parquet(run / "train_preds.parquet")
    assert not set(train["dataset"]) & {"szeh", "drive"}  # no held-out, no adult rows in training
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["disclaimer"] == DISCLAIMER and metrics["holdout"] == ["szeh"]
    assert set(metrics["splits"]) >= {"val", "test", "external"}
    assert "per_dataset" in metrics["splits"]["external"] and metrics["epochs_run"] == 1
    calib = json.loads((run / "calibration.json").read_text(encoding="utf-8"))
    assert calib["temperature"] > 0 and calib["fitted_on"] in ("val", "none")
    card = json.loads((run / "model_card.json").read_text(encoding="utf-8"))
    assert card["trained"] is True and card["label_mode"] == "soft" and card["intended_use"] == DISCLAIMER
    # DONE runs are skipped
    assert train_severity.main(args) == 0
    # --label-mode hard + --resume of a fresh run works too (no last.pt yet -> starts fresh)
    hard = ["--config", "configs/severity_hard.yaml", "--init", "none", "--run-name", "smoke_sev_hard", "--resume",
            "--epochs", "1", "--max-train-images", "10", *_data_args(synth), "--set", "train.size=64",
            "train.batch=4", "train.accum=1", "train.samples_per_epoch=8", "eval.batch=8", "mlflow.enabled=false",
            "eval.predict_train=false"]
    assert train_severity.main(hard) == 0
    hard_card = json.loads((synth["runs"] / "smoke_sev_hard" / "model_card.json").read_text(encoding="utf-8"))
    assert hard_card["label_mode"] == "hard"


SEG_SET = ["--set", "train.size=64", "train.batch=2", "train.accum=1", "train.crop_frac=1.0",
           "train.samples_per_epoch=4", "mlflow.enabled=false"]


def _seg(synth: dict[str, Any], *extra: str) -> int:
    from ropnet.train import train_seg

    return train_seg.main([*extra, "--epochs", "1", "--encoder-weights", "none", *_data_args(synth), *SEG_SET])


def test_train_seg_vessel_stages_and_pseudo(synth: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from ropnet.train import pseudo_label

    monkeypatch.setenv("ROPNET_MLFLOW", "0")
    runs = synth["runs"]
    assert _seg(synth, "--config", "configs/vessel.yaml", "--stage", "adult", "--run-name", "smoke_vessel_adult") == 0
    adult = json.loads((runs / "smoke_vessel_adult" / "metrics.json").read_text(encoding="utf-8"))
    assert adult["ablation_row"] == "adult only" and adult["n_images"]["train"] > 0
    assert adult["infant_test"]["available"] and 0.0 <= adult["dice"] <= 1.0 and 0.0 <= adult["iou"] <= 1.0

    assert _seg(synth, "--config", "configs/vessel.yaml", "--stage", "adult2infant", "--run-name", "smoke_vessel_a2i",
                "--init", str(runs / "smoke_vessel_adult" / "best.pt")) == 0
    a2i = json.loads((runs / "smoke_vessel_a2i" / "metrics.json").read_text(encoding="utf-8"))
    assert a2i["ablation_row"] == "adult -> infant" and a2i["init"]["init_run"] == "smoke_vessel_adult"
    # the infant held-out (test) set is never trained on: disjoint image ids
    test_ids = {r["image_id"] for r in a2i["infant_test"]["per_image"]}
    assert test_ids and a2i["n_images"]["infant_test"] == len(test_ids)

    out_root = synth["root"] / "processed"
    assert pseudo_label.main(["--model", str(runs / "smoke_vessel_a2i" / "best.pt"), "--round", "1",
                              "--max-images", "4", "--size", "64", "--out-root", str(out_root),
                              "--manifest", str(synth["manifest"]), "--splits", str(synth["splits"]),
                              "--data-root", str(synth["root"]), "--cache-root", str(synth["cache"]),
                              "--device", "cpu"]) == 0
    pr = out_root / "pseudo_r1"
    meta = json.loads((pr / "pseudo_meta.json").read_text(encoding="utf-8"))
    assert meta["n_images"] == 4 and meta["source_split"].startswith("train")
    base = pd.read_parquet(synth["splits"])
    lookup = dict(zip(base["image_id"], base["split"]))
    idx = pd.read_csv(pr / "index.csv")
    assert all(lookup[i] == "train" for i in idx["image_id"])  # TRAIN split only
    assert len(list(pr.glob("*_ignore.png"))) == 4

    assert _seg(synth, "--config", "configs/vessel.yaml", "--stage", "pseudo", "--run-name", "smoke_vessel_pseudo",
                "--init", str(runs / "smoke_vessel_a2i" / "best.pt"), "--pseudo-root", str(pr)) == 0
    ps = json.loads((runs / "smoke_vessel_pseudo" / "metrics.json").read_text(encoding="utf-8"))
    assert ps["ablation_row"] == "+ pseudo-labels" and ps["n_images"]["train_pseudo"] == 4
    assert "dropped" in ps["pseudo"]
    assert (runs / "smoke_vessel_pseudo" / "DONE").exists()


def test_train_seg_infant_and_disc(synth: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROPNET_MLFLOW", "0")
    runs = synth["runs"]
    assert _seg(synth, "--config", "configs/vessel.yaml", "--stage", "infant", "--run-name", "smoke_vessel_inf") == 0
    m = json.loads((runs / "smoke_vessel_inf" / "metrics.json").read_text(encoding="utf-8"))
    assert m["ablation_row"] == "infant only" and m["infant_test"]["n_images"] >= 1
    card = json.loads((runs / "smoke_vessel_inf" / "model_card.json").read_text(encoding="utf-8"))
    assert card["disclaimer"] == DISCLAIMER and card["evaluation"]["dice_mean"] == m["dice"]

    assert _seg(synth, "--config", "configs/disc.yaml", "--task", "disc", "--run-name", "smoke_disc") == 0
    d = json.loads((runs / "smoke_disc" / "metrics.json").read_text(encoding="utf-8"))
    assert d["task"] == "disc" and d["infant_test"]["available"]
    dcard = json.loads((runs / "smoke_disc" / "model_card.json").read_text(encoding="utf-8"))
    assert any("Small data" in c for c in dcard["limitations"])
    assert dcard["model"]["encoder"] == "resnet18" and dcard["model"]["in_channels"] == 3


def test_simclr_smoke_excludes_heldout_and_inits_severity(synth: dict[str, Any],
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from ropnet.models.severity import SeverityNet, load_backbone_weights
    from ropnet.train import simclr

    monkeypatch.setenv("ROPNET_MLFLOW", "0")
    args = ["--config", "configs/simclr.yaml", "--exclude-dataset", "szeh", "--backbone", "resnet18",
            "--run-name", "smoke_simclr", "--epochs", "1", *_data_args(synth),
            "--set", "model.imagenet_init=false", "train.size=64", "train.batch=4", "train.steps_per_epoch=2",
            "data.cache_size=64", "mlflow.enabled=false"]
    assert simclr.main(args) == 0
    run = synth["runs"] / "smoke_simclr"
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert "szeh" not in metrics["n_images"] and metrics["exclude_dataset"] == ["szeh"]
    assert "drive" in metrics["n_images"]  # adult images are used for pretraining
    assert metrics["epochs_run"] == 1 and np.isfinite(metrics["final_loss"])
    ckpt = torch.load(run / "backbone.pt", map_location="cpu", weights_only=False)
    assert ckpt["backbone_name"] == "resnet18" and ckpt["exclude_dataset"] == ["szeh"]
    rep = load_backbone_weights(SeverityNet("resnet18", pretrained=False), run / "backbone.pt")
    assert rep["missing"] == [] and rep["loaded"] > 0
    assert (run / "DONE").exists()
    # the excluded dataset never reaches pretraining (B0.3): asserted inside, re-checked on the selection here
    from ropnet.train.simclr import assert_excluded, select_pretrain_rows

    m = synth["df"]
    base = pd.read_parquet(synth["splits"])
    rows = select_pretrain_rows(m, base, ["szeh"])
    assert_excluded(rows, m, ["szeh"])
    with pytest.raises(AssertionError):
        assert_excluded(m, m, ["szeh"])


def test_train_severity_resume_after_early_stop_does_not_train_further(synth: dict[str, Any],
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression (review): a run that early-stopped and then failed during evaluation was resumed with --resume
    by train_all; the restored EarlyStopping state was ignored and training continued past the stopping point
    (and could replace best.pt). A resumed early-stopped run must go straight to evaluation."""
    from ropnet.train import train_severity

    monkeypatch.setenv("ROPNET_MLFLOW", "0")
    values = iter([0.9, 0.5, 0.95, 0.97, 0.99])  # best at epoch 0, worse at epoch 1 -> stop (patience 1)

    def fake_summary(o: Any, w: Any) -> dict[str, float]:
        v = next(values)
        return {k: v for k in ("val_loss", "val_plus_macro_auc", "val_rop_auc", "val_stage_macro_auc",
                               "val_stage_qwk", "val_multitask", "val_neg_loss")}

    monkeypatch.setattr(train_severity, "validation_summary", fake_summary)
    real_predict = train_severity.predict_df

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("evaluation crashed (simulated)")

    monkeypatch.setattr(train_severity, "predict_df", boom)
    args = ["--config", "configs/severity.yaml", "--holdout", "szeh", "--init", "none", "--run-name", "smoke_es",
            "--epochs", "4", *_data_args(synth), "--set", "train.size=64", "train.batch=4", "train.accum=1",
            "train.samples_per_epoch=8", "eval.batch=8", "mlflow.enabled=false", "train.grad_ckpt=false",
            "train.early_stopping.patience=1", "train.early_stopping.min_epochs=0", "eval.predict_train=false"]
    with pytest.raises(RuntimeError, match="simulated"):
        train_severity.main(args)
    monkeypatch.setattr(train_severity, "predict_df", real_predict)
    assert train_severity.main([*args, "--resume"]) == 0
    metrics = json.loads((synth["runs"] / "smoke_es" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["epochs_run"] == 2 and metrics["best_epoch"] == 0 and metrics["early_stopped"] is True


def test_train_severity_min_epochs_blocks_early_stop(synth: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """``train.early_stopping.min_epochs``: a best value in epoch 1 followed by worse epochs must not end the run
    before min_epochs (the release model was once kept from epoch 4, right after the warm-up)."""
    from ropnet.train import train_severity

    monkeypatch.setenv("ROPNET_MLFLOW", "0")
    values = iter([0.9, 0.5, 0.5, 0.5])

    def fake_summary(o: Any, w: Any) -> dict[str, float]:
        v = next(values)
        return {k: v for k in ("val_loss", "val_plus_macro_auc", "val_rop_auc", "val_stage_macro_auc",
                               "val_stage_qwk", "val_multitask", "val_neg_loss")}

    monkeypatch.setattr(train_severity, "validation_summary", fake_summary)
    args = ["--config", "configs/severity.yaml", "--holdout", "szeh", "--init", "none", "--run-name", "smoke_min",
            "--epochs", "4", *_data_args(synth), "--set", "train.size=64", "train.batch=4", "train.accum=1",
            "train.samples_per_epoch=8", "eval.batch=8", "mlflow.enabled=false", "train.grad_ckpt=false",
            "train.early_stopping.patience=1", "train.early_stopping.min_epochs=3", "eval.predict_train=false"]
    assert train_severity.main(args) == 0
    metrics = json.loads((synth["runs"] / "smoke_min" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["epochs_run"] == 3 and metrics["best_epoch"] == 0 and metrics["early_stopped"] is True
    assert metrics["monitor"] == "val_multitask"


def test_train_severity_full_run_is_not_reported_as_early_stopped(synth: dict[str, Any],
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Review finding: with min_epochs above the epoch budget the loop runs every epoch, so metrics.json must say
    early_stopped false even though the patience counter ran out."""
    from ropnet.train import train_severity

    monkeypatch.setenv("ROPNET_MLFLOW", "0")
    values = iter([0.9, 0.5, 0.5])

    def fake_summary(o: Any, w: Any) -> dict[str, float]:
        v = next(values)
        return {k: v for k in ("val_loss", "val_plus_macro_auc", "val_rop_auc", "val_stage_macro_auc",
                               "val_stage_qwk", "val_multitask", "val_neg_loss")}

    monkeypatch.setattr(train_severity, "validation_summary", fake_summary)
    args = ["--config", "configs/severity.yaml", "--holdout", "szeh", "--init", "none", "--run-name", "smoke_full",
            "--epochs", "3", *_data_args(synth), "--set", "train.size=64", "train.batch=4", "train.accum=1",
            "train.samples_per_epoch=8", "eval.batch=8", "mlflow.enabled=false", "train.grad_ckpt=false",
            "train.early_stopping.patience=1", "train.early_stopping.min_epochs=12", "eval.predict_train=false"]
    assert train_severity.main(args) == 0
    metrics = json.loads((synth["runs"] / "smoke_full" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["epochs_run"] == 3 and metrics["early_stopped"] is False

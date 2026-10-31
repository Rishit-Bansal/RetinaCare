# Training (Modules 2 and 3)

How to train every model of the project on the local GPU (CLAUDE.md B5.1-B5.5, B12). All commands run from the
repository root with the project venv (`.venv/Scripts/python.exe` on Windows, `.venv/bin/python` elsewhere); the
path contains spaces, so quote it. `scripts/train_all.py` (integration) calls these CLIs in the order of
`configs/experiments.yaml`.

Screening support only. Not a diagnosis.

## 0. Conventions shared by every training CLI

| Item | Behaviour |
|---|---|
| Run directory | `models/runs/<run_name>/` (`--run-name`, or a default derived from the config; `--runs-root` changes the parent) |
| Files in every run | `config.yaml` (resolved config, written at start and again at the end), `metrics.json` (`"status": "training"` while running), `model_card.json`, `train.log`, `last.pt` (every epoch), `best.pt`, and `DONE` (written last) |
| Skip finished runs | if `DONE` exists the CLI prints a message and exits 0; `--force` re-runs |
| Resume | `--resume` restores model / optimizer / scheduler / GradScaler / epoch / best metric / early stopping / RNG and the *current* batch size and accumulation (after OOM changes) from `last.pt`; without `last.pt` it starts fresh, so orchestration can always pass `--resume` |
| GPU profile | `size`, `batch`, `accum` (and `grad_ckpt` for severity) default to `configs/gpu_profile.yaml` (written by `scripts/check_gpu.py`); a non-null value in the YAML config or `--set` wins |
| Overrides | `--set KEY=VALUE ...` (dotted keys, YAML values), e.g. `--set train.epochs=10 loss.w_rop=0.25` |
| Precision | fp16 autocast + GradScaler, `cudnn.benchmark` on, contiguous NCHW (no channels_last with fp16: ~5x slower on this GPU) |
| Out of memory | the step is caught, memory freed, batch halved, accumulation doubled (same effective batch), DataLoader rebuilt, epoch continues; events are listed in `metrics.json: oom_events` |
| Temperature | GPU temperature logged every epoch (pynvml); between epochs the run pauses while the GPU is above 87 C (poll 30 s, max 30 min; `train.temp_*`) |
| MLflow | file store under `mlruns/`; any MLflow failure logs one warning and training continues (`--set mlflow.enabled=false` or `ROPNET_MLFLOW=0` to disable) |
| Data | manifest `data/interim/manifest.parquet`, base splits `data/interim/splits_base.parquet`, caches `data/processed/{sev,seg}_{size}`; override with `--manifest`, `--splits`, `--cache-root`, `--data-root` |
| Common flags | `--device auto|cuda|cpu`, `--num-workers N`, `--seed N`, `--epochs N`, `--max-train-images N` (smoke tests) |
| Leakage | every script asserts its held-out data never reaches training before building a model (B0.3, B3) |

## 1. GPU check (B12, run once)

```bash
.venv/Scripts/python.exe scripts/check_gpu.py            # profile + ~1 min speed test -> configs/gpu_profile.yaml
.venv/Scripts/python.exe scripts/check_gpu.py --no-speed-test
.venv/Scripts/python.exe scripts/check_gpu.py --allow-cpu   # no CUDA: writes the small profile with device: cpu
```

Profile from FREE VRAM: `< 6 GB` small, `6 to < 8 GB` medium, `>= 8 GB` large. Exit code 1 without CUDA unless
`--allow-cpu`. On this laptop (RTX 5060, 6.9 GB free) the profile is **medium**: severity 448 px batch 8 x 3,
vessel U-Net 640 px batch 4 x 2 (384 px crops), disc / ridge 512 px, SimCLR 256 px batch 64. The measured
throughput and epoch-time estimates are in `configs/gpu_profile.yaml: speed_test`.

Note: the first training steps of every new input shape are slow (CUDA / cuDNN warm-up and `cudnn.benchmark`
auto-tuning, about 1-2 minutes for EfficientNet-B3 on this GPU). The trainers therefore drop the last partial
training batch and pad the last evaluation batch so each run uses one training and one evaluation shape.

## 2. Vessel U-Net, three stages + pseudo-labels (B5.2; Module 3, O3 / G4 / S3)

All four stages report Dice and IoU on the same HVDROPDB 20 % patient-level hold-out (`metrics.json: infant_test`,
`dice`, `iou`, `ablation_row`). The hold-out is never trained on (asserted) and never used for model selection;
early stopping uses a validation carve-out of the 80 % part (adult stage: 10 % adult validation split).

```bash
# stage 1: adult masks (DRIVE / STARE / CHASE / HRF / FIVES)            -> ablation row "adult only"
.venv/Scripts/python.exe -m ropnet.train.train_seg --config configs/vessel.yaml --stage adult --run-name vessel_adult
# infant masks only (ImageNet encoder)                                   -> "infant only"
.venv/Scripts/python.exe -m ropnet.train.train_seg --config configs/vessel.yaml --stage infant --run-name vessel_infant
# stage 2: infant fine-tuning from the adult checkpoint                  -> "adult -> infant"
.venv/Scripts/python.exe -m ropnet.train.train_seg --config configs/vessel.yaml --stage adult2infant \
    --init models/runs/vessel_adult/best.pt --run-name vessel_adult2infant
# stage 3, round 1: Frangi pseudo-labels on unlabelled infant TRAIN-split images (never val / test / external)
.venv/Scripts/python.exe -m ropnet.train.pseudo_label --model models/runs/vessel_adult2infant/best.pt --round 1 \
    --max-images 2000
.venv/Scripts/python.exe -m ropnet.train.train_seg --config configs/vessel.yaml --stage pseudo \
    --init models/runs/vessel_adult2infant/best.pt --pseudo-root data/processed/pseudo_r1 --run-name vessel_pseudo_r1
# round 2 uses the round-1 model; it is not generated if that model's held-out (validation) Dice dropped
.venv/Scripts/python.exe -m ropnet.train.pseudo_label --model models/runs/vessel_pseudo_r1/best.pt --round 2
.venv/Scripts/python.exe -m ropnet.train.train_seg --config configs/vessel.yaml --stage pseudo \
    --init models/runs/vessel_pseudo_r1/best.pt --pseudo-root data/processed/pseudo_r2 --run-name vessel_pseudo_r2
```

- `train_seg` flags: `--config`, `--task vessel|disc|ridge`, `--stage adult|infant|adult2infant|pseudo`, `--init PATH`
  (previous stage checkpoint; `adult2infant` / `pseudo` default to the paths in `configs/vessel.yaml: stages`),
  `--pseudo-root PATH` (default `data/processed/pseudo_r1`), `--encoder-weights imagenet|none`, plus the common flags.
- Pseudo-labels (`data/processed/pseudo_r{N}/`): `{safe_id}.png` (positive where the Frangi filter, `v >= q0.92`,
  and the stage-2 model agree on vessel) and `{safe_id}_ignore.png` (uncertain band `q0.60 < v < q0.92`, every
  filter / model disagreement and the area outside the FOV get no loss); `pseudo_meta.json`, `index.csv`.
- Stop rule: if round N's model has a lower validation Dice than the model it was initialised from,
  `pseudo_label --round N+1` writes `pseudo_r{N+1}/STOPPED.json` instead of labels, and
  `train_seg --stage pseudo --pseudo-root pseudo_r{N+1}` writes a skipped run (`metrics.json: skipped=true`, `DONE`),
  so the previous round's model is kept. `metrics.json: pseudo.dropped` records the comparison for every pseudo run.
- `pseudo_label` flags: `--model PATH` (required), `--round N`, `--max-images N` (default `pseudo.max_images`),
  `--size` (default: the model's training size), `--out-root`, `--manifest`, `--splits`, `--cache-root`,
  `--data-root`, `--device`, `--force`, `--no-stop-check`.

## 3. Optic disc and ridge U-Nets (B5.3)

```bash
.venv/Scripts/python.exe -m ropnet.train.train_seg --config configs/disc.yaml --task disc --run-name disc
.venv/Scripts/python.exe -m ropnet.train.train_seg --config configs/ridge.yaml --task ridge --run-name ridge
```

Small U-Nets (ResNet-18 encoder, 3-channel input, 512 px) on the HVDROPDB disc / ridge masks with the same 80/20
patient-level hold-out. The model card records Dice / IoU and the small-data caveat.

## 4. Severity model (B5.1; Module 2, O1 / O2 / RQ1)

```bash
# main model: soft labels (FARFUM-RoP grader shares), EfficientNet-B3, all datasets (research home, release candidate)
.venv/Scripts/python.exe -m ropnet.train.train_severity --config configs/severity.yaml --run-name sev_mt_effb3_s42
# RQ1 ablation arm: majority vote (FARFUM-RoP extra.majority_vote, ties -> consensus) / one-hot elsewhere
.venv/Scripts/python.exe -m ropnet.train.train_severity --config configs/severity_hard.yaml --run-name sev_hard_s42
# seeds for the ablation
.venv/Scripts/python.exe -m ropnet.train.train_severity --config configs/severity.yaml --seed 1 --run-name sev_soft_s1
# leave-one-dataset-out (RQ2 / G2): the held-out dataset becomes the 'external' split
.venv/Scripts/python.exe -m ropnet.train.train_severity --config configs/severity.yaml --holdout farfum \
    --run-name sev_soft_lodo_farfum
# backbone comparison (the other release candidate)
.venv/Scripts/python.exe -m ropnet.train.train_severity --config configs/severity_convnext.yaml --run-name sev_mt_convnext_s42
# backbone benchmark (reports/backbone_benchmark.md): nine more backbones, seed 42 first, then seeds 1 and 2 for the
# top 3 on validation val_multitask (configs/experiments.yaml backbone_benchmark; only the backbone changes).
# The runs are the sev_bb_* entries of configs/experiments.yaml; for example two of them:
.venv/Scripts/python.exe scripts/train_all.py --only sev_bb_resnet50_s42,sev_bb_swint_s42
# adult-data strategy S4: SimCLR-initialised backbone (same splits / budget, only the init changes)
.venv/Scripts/python.exe -m ropnet.train.train_severity --config configs/severity.yaml --holdout farfum \
    --init simclr:models/runs/simclr_ex_farfum/backbone.pt --run-name sev_s4_lodo_farfum
# smoke test
.venv/Scripts/python.exe -m ropnet.train.train_severity --config configs/severity.yaml --max-train-images 300 \
    --epochs 1 --run-name smoke_sev --set train.samples_per_epoch=600
```

Flags: `--config`, `--holdout DATASET ...`, `--label-mode soft|hard`, `--backbone NAME`,
`--init imagenet|none|simclr:PATH|weights:PATH`, `--run-name`, `--epochs`, `--seed`, `--resume`, `--force`,
`--max-train-images N`, `--max-eval-images N`, `--manifest`, `--splits`, `--runs-root`, `--cache-root`,
`--data-root`, `--device`, `--num-workers`, `--set`.

Protocol: experiment split from the base splits (`ropnet.data.splits.experiment_split`), then
`assert_no_patient_overlap`, `assert_external_not_in_train` and the md5 duplicate check; adult rows are excluded
entirely; baby rows need at least one plus / ROP / stage label. Loss = `w_plus * corn_soft_loss + w_rop * BCE +
w_stage * corn_loss` (each masked to rows with that label). Dataset-balanced, then class-balanced sampler; an epoch
is `train.samples_per_epoch` draws (configs/severity.yaml). AdamW (backbone 3e-5, heads 3e-4), 3 warm-up epochs then cosine,
30 epochs; best checkpoint and early stopping (patience 8, at least 12 epochs) on `val_multitask`, the mean of
validation plus macro-AUC, ROP AUC and stage QWK (the parts that can be computed). Every research run uses this
recipe (CLAUDE.md B5.1). After training, `best.pt`
predicts the full train / val / test / external splits; one temperature is fitted on validation only.

Outputs (besides the common files):

| File | Content |
|---|---|
| `{train,val,test,external}_preds.parquet` | `image_id, dataset, subset, camera, patient_id, eye, split, plus_label, plus_soft, n_graders, rop_label, stage_label, bleeding_label, ga_weeks, bw_grams, pma_weeks, extra, plus_majority, plus_logit0/1, rop_logit, stage_logit0..2, p_normal/p_preplus/p_plus (raw), vsi_raw, rop_prob, stage_p0..3, p_*_cal (temperature-scaled), vsi (calibrated), temperature` |
| `{split}_embeddings.npy` | `[N, 256]` float32 embeddings, row-aligned with the parquet (OOD detector / bleeding probe) |
| `calibration.json` | `temperature, fitted_on: "val", n_val, ece_val_before, ece_val_after, per_external {dataset: {ece, n}}, per_test_dataset` |
| `metrics.json` | per split: `all`, `per_dataset`, `per_camera` -> `plus` (calibrated, `ropnet.eval.metrics.severity_metrics`), `plus_uncalibrated`, `plus_vs_majority_vote`, `rop`, `stage`; plus history, best epoch, OOM events |

`ropnet.train.predict.predict_df(model, df, size, batch)` runs the same inference for any manifest rows (used by
the evaluation scripts); `add_calibrated(pred, T)` adds calibrated probabilities and the VSI.

## 5. SimCLR pretraining (adult-data strategy S4, B5.5)

```bash
.venv/Scripts/python.exe -m ropnet.train.simclr --config configs/simclr.yaml --exclude-dataset farfum --run-name simclr_ex_farfum
```

Same backbone as the severity model (`efficientnet_b3`; `resnet18` only on the small profile, recorded in the model
card and in `backbone.pt`, and then the severity run must use `--backbone resnet18`). Data: every adult image plus
infant base-TRAIN images; the `--exclude-dataset` dataset (the LODO held-out set) is removed together with any image
sharing a patient or file with it (asserted). lightly `SimCLRProjectionHead` + `NTXentLoss`, two fundus-friendly
views per image from the `sev_448` cache, fixed budget (`train.epochs`, optional `train.steps_per_epoch`).
Output: `backbone.pt` (`{"state_dict", "backbone_name", ...}`) for `train_severity --init simclr:PATH`.
Flags: `--config`, `--exclude-dataset DATASET ...`, `--backbone`, `--run-name`, `--epochs`, `--seed`, `--resume`,
`--force`, `--max-train-images`, `--manifest`, `--splits`, `--runs-root`, `--cache-root`, `--data-root`,
`--device`, `--num-workers`, `--set`.

## 6. ONNX export and release bundle (B8; INTERFACES sections 3, 4, 6)

```bash
.venv/Scripts/python.exe scripts/export_onnx.py --severity models/runs/sev_mt_convnext_s42 \
    --vessel models/runs/vessel_pseudo_r1 --disc models/runs/disc --ridge models/runs/ridge --out models/release
```

Writes `severity.onnx` (input `image [N,3,S,S]`; outputs `plus_logits [N,2]`, `rop_logit [N,1]`,
`stage_logits [N,3]`, `embedding [N,256]`, `cam [N,h,w]`), `vessel.onnx` / `disc.onnx` / `ridge.onnx` (input
`image [N,C,S,S]`, output `prob [N,1,S,S]`), opset 17 with a dynamic batch axis. Each file is checked with
onnxruntime against PyTorch (fp32, max abs diff < 1e-3, different batch size than the export) and the result is
written to `<name>.verify.json`; exit code 1 if a check fails. `release.json` holds `model_version`
(`severity-<backbone short>-YYYY.MM.DD`, or `STUB` without a severity model), `severity_size`, `seg_size`,
`disc_ridge_size`, SHA-256 hashes of every file and the verification results; `calibration.json` is copied from
the severity run. Components left out keep their existing files (the ML service runs missing ones in stub mode).

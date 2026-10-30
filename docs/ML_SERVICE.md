# ML service (Module 4, M4.2)

FastAPI + ONNX Runtime service behind the Node API. Spec: CLAUDE.md B8. Binding contract: docs/INTERFACES.md §5–§6.
Code: `ml/ropnet/serve/` (`app.py`, `inference.py`, `artifacts.py`, `stub.py`, `schemas.py`). Config: `configs/serve.yaml`.

> Every response carries `"disclaimer": "Screening support only. Not a diagnosis."`. It is screening support
> only, not a diagnosis. The service never invents numbers. Without a trained severity model it runs in a
> clearly labelled **stub (demo) mode**.

## Run

```bash
# from the repo root (the path contains spaces, so quote it)
".venv/Scripts/python.exe" -m uvicorn ropnet.serve.app:app --port 8000
# CPU only:   ROP_DEVICE=cpu ".venv/Scripts/python.exe" -m uvicorn ropnet.serve.app:app --port 8000
# other bundle: ROP_RELEASE_DIR=path/to/release ...
```

Start-up loads the release bundle, creates the ONNX Runtime sessions and runs one synthetic warm-up image through
every stage. The warm-up also JIT-compiles skan/numba and initialises CUDA. It takes about 5 s on CPU and about
16 s with CUDA. Logs are JSON lines on stderr: start-up summary, one `request` line per request (with
`request_id`, also returned as the `X-Request-ID` header) and one `analysis` line per analysis. Image content is
never logged.

| Environment variable | Default | Meaning |
|---|---|---|
| `ROP_RELEASE_DIR` | `models/release` | release bundle directory |
| `ROP_MODEL_CARD` | `models/model_card.json` | model card served by `/model-card` |
| `ROP_DEVICE` | `auto` | `auto` (CUDA if it works, else CPU), `cuda`, `cpu` |
| `ROP_MAX_UPLOAD_MB` | `10` | upload limit |
| `ROP_CORS_ORIGINS` | see yaml | extra allowed origins, comma-separated. Any `localhost` / `127.0.0.1` port is always allowed. |
| `ROP_WARMUP` | `1` | `0` skips the warm-up |
| `ROP_LOG_LEVEL` | `INFO` | log level |

### GPU (CUDA) on Windows

`onnxruntime-gpu` 1.31 needs CUDA 13 and cuDNN 9. torch cu128 ships only CUDA 12 DLLs, so the CUDA runtime wheels
are installed through `onnxruntime-gpu[cuda,cudnn]` (listed in `ml/requirements.txt`). At start-up the service
calls `onnxruntime.preload_dlls()`. If the CUDA provider still cannot be created, every session falls back to
`CPUExecutionProvider` cleanly. `/health.providers` shows which providers are actually active. We measured the
CUDA and CPU outputs on the same image and they agree to about 1e-9 in probability.

## Endpoints

### `GET /health`

```json
{"status": "ok", "mode": "real" | "stub", "model_version": "severity-effb3-YYYY.MM.DD" | "STUB",
 "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
 "components": {"severity": true, "vessel": true, "disc": true, "ridge": true, "ood": true, "bleeding": false},
 "stub_components": [], "sizes": {"severity_size": 448, "seg_size": 640, "disc_ridge_size": 512},
 "calibrated": true, "thresholds": {"quality_tuned_on": "...", "policy_tuned_on": "..."},
 "problems": [], "warmup_ms": 16434.0, "warmup_error": null,
 "disclaimer": "Screening support only. Not a diagnosis."}
```

- `mode` is `real` only when `severity.onnx` loaded.
- `components.X` is true only when that component runs a released model.
- `providers` is `[]` when no ONNX model is loaded.
- `problems` lists every file that was rejected, with the reason.

### `GET /model-card`

Returns the contents of `models/model_card.json`, written by `scripts/make_model_card.py`. It is the only source
of numbers shown in the app. If the file is missing, the response is
`{"trained": false, "message": "not trained yet", "disclaimer": ...}`. If the file is unreadable, the same body
comes back plus an `error` field.

### `POST /v1/analyze`

Multipart form fields:

- `image` (required): JPEG or PNG, at most 10 MB.
- `ga_weeks` (20–45), `bw_grams` (200–6000), `pma_weeks` (20–80) (optional numbers).
- `camera` (optional string, at most 64 characters).

The clinical fields are validated and recorded in the request. The released models do not use them.

Errors are JSON, `{"error": {"code", "message"}, "disclaimer"}`:

| Status | `error.code` | When |
|---|---|---|
| 400 | `missing_image`, `empty_image`, `invalid_image` (cannot decode, or smaller than 32 px), `invalid_field`, `invalid_request` | bad request |
| 413 | `payload_too_large` | more than 10 MB |
| 415 | `unsupported_media_type` | content type is not `image/jpeg` or `image/png`, or the bytes are not JPEG/PNG (magic-number check) |
| 503 | `not_ready` | still starting |
| 500 | `internal_error` | unexpected error (logged with the request id) |

Response: exactly the CLAUDE.md B8 JSON. Every key is always present. Extra keys are marked "extra" below.

```json
{
  "model_version": "severity-effb3-YYYY.MM.DD",
  "quality": {"ok": true, "reasons": [], "codes": [], "scores": {"blur": 107.2, "brightness": 97.1, "glare": 0.0}},
  "ood": {"flag": false, "distance": 2.40, "threshold": 7.9},
  "severity": {"vsi": 5.03, "probs": {"normal": 0.27, "preplus": 0.46, "plus": 0.28}, "label": "preplus",
               "confidence": 0.46, "calibrated": true,
               "stage_probs": {"none": 0.7, "stage1": 0.2, "stage2": 0.07, "stage3": 0.03}, "temperature": 1.3},
  "bleeding": {"prob": 0.05, "available": true, "reason": ""},
  "decision": {"code": "REFER_REVIEW", "reasons": ["Pre-plus or plus signs — specialist review advised"]},
  "evidence": {
    "vessel_features": {"tortuosity_top10": 1.03, "tortuosity_median": 1.02, "width_top20_px": 2.7,
                        "density": 0.03, "branches": 14, "roi_px": 111188, "disc_found": true},
    "overlays": {"vessels_png": "<base64>", "ridge_png": "<base64>", "gradcam_png": "<base64>"},
    "disc": {"x": 312.4, "y": 301.9, "diameter_px": 76.8, "found": true},
    "overlay_size": 640},
  "rop_prob": 0.81,
  "timing_ms": {"decode": 11, "quality": 34, "severity": 71, "ood": 0.3, "bleeding": 0.1, "segmentation": 145,
                "disc_ridge": 112, "features": 383, "overlays": 132, "policy": 0.1, "total": 970},
  "stub_components": [],
  "disclaimer": "Screening support only. Not a diagnosis."
}
```

(The numbers above only show the format. They are not results.)

Field notes:

- **Numbers** are finite JSON numbers. NaN is never serialised. `null` appears only where a value is truly
  unavailable:
  - `ood.distance` and `ood.threshold` are `null` when no OOD detector is loaded, or in stub mode. `ood.flag` is
    then `false`.
  - `bleeding.prob` is `null` when the probe is unavailable. `bleeding.reason` then says why: for example, the
    probe was not trained, or bleeding is folded into the OOD flag because fewer than about 50 positive babies
    were available.
  - `rop_prob` is `null` when the severity model has no `rop_logit` output.
- **severity**:
  - `probs` = `np_corn_probs(plus_logits, T)`, with T from `calibration.json`. T = 1 without that file, and then
    `calibrated` is `false`.
  - `vsi` = 1 + 4(p_preplus + 2 p_plus), in the range 1–9.
  - `label` = argmax of `probs`. `confidence` = max(`probs`).
  - `stage_probs` (extra) come from the stage CORN head and are uncalibrated. `stage3` means stage 3 or worse.
  - `temperature` (extra) is the T used, or `null`.
- **rop_prob** (extra, top level) = sigmoid(`rop_logit`), uncalibrated.
- **quality** comes from the rule-based check (`ropnet.safety.quality`) run on the raw photo. `codes` (extra) are
  machine-readable reason codes.
- **decision** comes from `ropnet.safety.policy.decide` (B5.6 order): RETAKE, then NOT_SURE (OOD), then
  low confidence (REFER_REVIEW with the ROP reason and "Plus status uncertain" when `rop_prob >= t_rop`, REFER_URGENT
  with the urgent plus/VSI reasons first when the urgent rule also fires, otherwise NOT_SURE), then REFER_URGENT, then REFER_REVIEW (pre-plus/plus, then ROP signs with
  `rop_prob >= t_rop`, then bleeding), then NO_REFERRAL. When the ROP rule fires inside another decision, its reason is
  added to that decision's reasons. Thresholds come from `policy.json`. The provisional defaults apply when it is missing.
- **evidence**:
  - The overlays are PNGs of the FOV-cropped, square-padded photo at `seg_size` (`overlay_size`, extra).
  - `disc` coordinates are pixel coordinates in that overlay. The disc/ridge model's disc is rescaled from
    `disc_ridge_size` to `seg_size`.
  - `vessel_features` (keys from `ropnet.explain.vessel_features`) are measured on the vessel map in the
    posterior-pole ROI (2.5 × disc diameter, disc excluded) at `seg_size`. If `seg_size` exceeds
    `features_max_side` (768), the map is downscaled first and `width_top20_px` is converted back to seg pixels.
  - `gradcam_png` is the CAM output of `severity.onnx` (`cam` = relu(Σ_c (v0+v1)_c F_c)), resized onto the photo.
- **timing_ms** (extra): wall-clock milliseconds per stage, plus `total`.
- **stub_components** (extra): every component not loaded from the release (see below). It is `[]` for a
  complete release.

## Release bundle and stub behaviour

`ropnet.serve.artifacts.load_release` scans `ROP_RELEASE_DIR`, which contains `release.json` (`model_version`,
`severity_size`, `seg_size`, `disc_ridge_size`, `files`, `created`), the four `.onnx` files and five `.json` files.
A file is rejected, and its component then runs in stub mode, when any of these holds:

- The file is missing or empty.
- Its SHA-256 differs from `release.json: files[name]` (a hex string or `{"sha256": ...}`).
- The JSON is invalid.
- A required key is missing (`calibration.temperature` must be > 0, `ood` must be calibrated, `bleeding.available`
  must be present).
- For ONNX models: the inputs/outputs do not match INTERFACES §3/§4. The input must be `image` [N,C,S,S] with C = 3
  (severity, disc, ridge) or 4 (vessel). The required outputs are `plus_logits` + `embedding` (severity) and `prob`
  (segmentation). `rop_logit`, `stage_logits` and `cam` are optional.

A model with a fixed spatial input size overrides the size given in `release.json`, and a warning is recorded.

| Missing component | Stub behaviour | Listed as |
|---|---|---|
| `severity.onnx` | `model_version: "STUB"`, `mode: "stub"`. Deterministic stub logits seeded by the SHA-256 of the image bytes (N(0, 1.5²), so all classes occur). `calibrated: false`. `decision.reasons[0] == "Demo mode — not trained"`. The CAM overlay is a smooth seeded map stamped "DEMO MODE - NOT TRAINED". OOD and bleeding cannot run without the embedding. | `severity`, `calibration`, `ood`, `bleeding` |
| `vessel.onnx` | Classical Frangi map (CLAHE'd green, sigmas 1–4, FOV quantile 0.90, components < 30 px removed). The vessel features are measured on it. The overlay is stamped "CLASSICAL FILTER - NO MODEL". | `vessel` |
| `disc.onnx` | `disc_from_prob` fallback: FOV centre, diameter = 0.12 × FOV width, `found: false` | `disc` |
| `ridge.onnx` | Empty ridge map. The overlay is stamped "DEMO MODE - NOT TRAINED". | `ridge` |
| `calibration.json` | T = 1, `calibrated: false` | `calibration` |
| `ood.json` | `{"flag": false, "distance": null, "threshold": null}` | `ood` |
| `bleeding.json` | `{"prob": null, "available": false, "reason": "bleeding probe not trained yet"}`. A file with `available: false` is a documented decision, not a stub. | `bleeding` |
| `quality.json` | provisional default thresholds (`tuned_on: "defaults — not tuned"`) | `quality_thresholds` |
| `policy.json` | provisional default thresholds | `policy_thresholds` |

The quality check and the classical vessel measurements still run for real in stub mode. The severity numbers are
always stub numbers there, and they are labelled as such everywhere: `model_version`, `calibrated`, the decision
reason, `stub_components` and the overlay stamps. The web app shows its "Demo mode — not trained" banner whenever
`model_version == "STUB"`.

## Performance

Measured on 2026-10-26 on an RTX 5060 Laptop GPU, Windows 11, onnxruntime-gpu 1.31. The input was a
1600×1200 synthetic fundus JPEG, with 6 images per run after warm-up. These are latency measurements only.

| Models | Provider | Median / max total per image | Main stages (median ms) |
|---|---|---|---|
| Realistic-cost random-weight models: EfficientNet-B3 @448 + 3 × U-Net(EfficientNet-B3) @640/512/512 | CUDA | **970 / 977 ms** | severity 71, segmentation 145, disc+ridge 112, features 383, overlays 132, quality 54 |
| same | CPU | 1978 / 2200 ms | severity 62, segmentation 565, disc+ridge 810, features 380, overlays 117 |
| Tiny test-fixture ONNX models at the release sizes 448/640/512 (pipeline overhead) | CPU | 711 / 842 ms | segmentation 184, disc+ridge 133, features 76, overlays 151 |
| No release (stub mode: Frangi vessel map) | CPU | 718 / 752 ms | segmentation (Frangi) 527, features 29, overlays 114 |

Both targets are met: under 1.5 s per image on GPU, and about 4 s on CPU. The `features` stage, which runs skan on
the vessel map, is the largest classical cost. The random-weight U-Net produces a dense, noisy map, which is the
worst case. A trained vessel model gives a sparser map. The map is processed at `seg_size` and capped by
`features_max_side`. Responses are about 1.5 MB because they carry three 640 px base64 PNG overlays.

## Tests

```bash
".venv/Scripts/python.exe" -m pytest ml/tests -q -k "serve"
```

- `ml/tests/fixtures_serve.py` builds tiny ONNX models with torch, using the exact contract names and shapes. It
  also writes fixture JSON files and a `release.json` into tmp dirs, and generates synthetic fundus images. No
  dataset is read.
- `test_serve_contract.py`: every B8 key and JSON type, in stub mode and in real mode, for PNG, JPEG and
  quality-fail images. It also checks the pydantic schema, that no NaN appears, the allowed extra keys, the probs
  and VSI consistency, the health schema and that errors carry the disclaimer.
- `test_serve_stub.py`: health in stub mode, the model-card fallback, stub labelling, determinism, bad uploads
  (400/413/415), RETAKE on quality failure, CORS, and the stub helpers (SHA-256 seed, Frangi line detection).
- `test_serve_real.py`: hand-checked temperature scaling (T = 2 on the constant fixture logits (2, −1) gives
  (0.2689, 0.4551, 0.2760) and VSI 5.0283; without calibration, (0.1192, 0.6439, 0.2369) and VSI 5.4707). It also
  covers OOD flag → NOT_SURE, quality failure → RETAKE even when the image is also OOD, low confidence →
  NOT_SURE, bleeding on/off, and the per-component stub fallback for missing, corrupt, wrong-interface and
  hash-mismatch files. Finally it checks the disc rescaling (hand-checked), thread safety and determinism, and
  the warm-up.

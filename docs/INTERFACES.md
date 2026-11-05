# Interface contract (binding for every module)

This file pins the interfaces between the four modules of `CLAUDE.md` (Part C, "Interfaces").
Anything not pinned here is the owning module's choice. Change this file first if an interface must change.

## 0. Environment facts

- Windows 11, Git Bash + PowerShell. Repo root: `rop-screening/` (path contains spaces — always quote paths).
- Python venv: `.venv/` (Python 3.11). Run Python as `.venv/Scripts/python.exe` (Windows) / `.venv/bin/python` (POSIX).
  `ropnet` is installed editable from `ml/`. Tests: `.venv/Scripts/python.exe -m pytest ml/tests -q`.
- Installed: torch 2.11+cu128 (RTX 5060 Laptop, 8 GB, sm_120), timm 1.0.30, segmentation-models-pytorch 0.5,
  albumentations 2.0.8, opencv 5, scikit-image 0.26, skan 0.13, scikit-learn, lightgbm, pandas, pyarrow, mlflow-skinny 3.x,
  lightly 1.5.26, onnx, onnxruntime-gpu 1.31 (CPU + CUDA providers), fastapi, uvicorn, pydantic 2, pytest, httpx, grad-cam.
- GPU performance fact (measured on this RTX 5060 Laptop, torch 2.11/cu128): `channels_last` + fp16 autocast makes
  EfficientNet ~5x slower (23 vs 104 img/s at 384 px, batch 8). Use the default contiguous NCHW memory format with fp16
  autocast + GradScaler (or channels_last only together with bf16). EfficientNet-B3 384 px: ~104 img/s training;
  ConvNeXt-Tiny 448 px: ~90 img/s; U-Net(EffB3) 384 px crops: measure with NCHW.
- Node 22 + npm 11. **No Docker and no make** on this machine (native fallbacks are required; see §8). The API stores its data in a SQLite file (`node:sqlite`), so no database server is needed.
- Constants: `ropnet.config.DISCLAIMER == "Screening support only. Not a diagnosis."`, paths in `ropnet.config`
  (`ROOT, CONFIGS, DATA, RAW, INTERIM, PROCESSED, MODELS, RUNS, RELEASE, REPORTS, MANIFEST_PATH`), helpers
  `load_config, gpu_profile, set_seed, save_json, load_json, save_run_metadata`.

## 1. Manifest (`data/interim/manifest.parquet`) — owner M1

One row per image. Columns and dtypes (validated by `ropnet.data.manifest.validate_manifest`):

| column | dtype | notes |
|---|---|---|
| image_id | str | globally unique, `"{dataset}/{local_id}"` |
| path | str | path relative to repo root, forward slashes |
| dataset | str | farfum, czech, hvdropdb, szeh, drive, stare, chase, hrf, fives, aptos |
| domain | str | baby / adult |
| subset | str | free text, e.g. hvdropdb `cls`, `vessel_seg`, `disc_seg`, `ridge_seg`; "" otherwise |
| patient_id | str | `"{dataset}/{baby}"`; falls back to image_id with a logged warning |
| eye | str | OD / OS / unknown |
| camera | str | retcam3, retcam_envision, retcam_shuttle, phoenix_icon, neo, retcam, unknown |
| plus_label | int8 | 0 normal, 1 pre-plus, 2 plus, -1 missing |
| plus_soft | list[float] or None | [p0,p1,p2]; grader shares for FARFUM, one-hot otherwise, None if missing |
| n_graders | int8 | number of graders who graded the image: 1-3 for FARFUM in the public release (5 graders overall, not all grade every image), else 1 (0 if no plus label) |
| rop_label | int8 | 1 ROP, 0 no ROP, -1 missing |
| stage_label | int8 | 0 none, 1, 2, 3 (=stage 3 or worse), -1 missing |
| bleeding_label | int8 | 1 haemorrhage, 0 none, -1 missing |
| ga_weeks, bw_grams, pma_weeks | float | NaN if missing |
| has_vessel_mask, has_disc_mask, has_ridge_mask | bool | |
| vessel_mask_path, disc_mask_path, ridge_mask_path | str | "" if none (relative path) |
| fov_mask_path | str | "" if none (dataset-provided FOV masks, e.g. DRIVE) |
| md5 | str | MD5 of the image file bytes (duplicate / leakage checks across subsets and splits) |
| extra | str | JSON string with dataset-specific fields (e.g. grader votes, diagnosis codes, `official_split`) |

Adult rows: plus/rop/stage/bleeding labels are always -1 (hard rule: adults are never "no ROP" negatives).

The experiment split is NOT stored in the base manifest; `ropnet.data.splits` adds a `split` column per experiment
(`train`/`val`/`test`/`external`). The base 70/15/15 patient-level split per dataset is stored in
`data/interim/splits_base.parquet` (`image_id, split`) and must be stable across runs (seed 42).

LODO_TASKS (as built, from the data actually released): plus = farfum, czech; rop = farfum, czech, hvdropdb, szeh;
stage = czech, szeh. HVDROPDB v3 has no plus or stage labels (see data/DATASETS_FOUND.md).

## 2. Preprocessing (`ropnet.preprocess`) — owner M1 (identical in training and serving)

```python
from ropnet.preprocess import load_image, preprocess_image, PreprocessResult, fov_mask
img = load_image(path_or_bytes)                      # RGB uint8 HxWx3; accepts str/Path/bytes; unicode-safe
res = preprocess_image(img, size=448, vessel=False)   # -> PreprocessResult
res.image   # uint8 size x size x 3: FOV-cropped, square-padded, resized, illumination-corrected, CLAHE(L, clip 2.0)
res.green   # uint8 size x size: CLAHE'd green channel (only when vessel=True, else None)
res.fov     # bool size x size FOV mask in output coordinates
res.meta    # dict: orig_shape, bbox (x0,y0,x1,y1), pad (top,bottom,left,right), scale, fov_found (bool)
res.raw_resized  # uint8 size x size x 3 FOV-cropped/padded/resized image WITHOUT illumination/CLAHE (for overlays & quality)
```
`ropnet.preprocess.augment`: `severity_train_aug(size)`, `severity_eval_aug(size)`, `seg_train_aug(size)`, `seg_eval_aug(size)`
(albumentations; images in, images out — normalisation is separate), `to_tensor(img_uint8) -> torch.float32 CxHxW`
normalised with ImageNet mean/std, `IMAGENET_MEAN`, `IMAGENET_STD`.
`ropnet.preprocess.cache`: `cached_path(image_id, kind, size) -> Path` under `data/processed/{kind}_{size}/`,
`build_cache(df, kind, size, workers)`; kinds: `sev` (RGB PNG), `seg` (RGB PNG + `_g.png` green + `_fov.png`), masks are
warped with the same geometry via `warp_mask(mask, meta, size)`.

## 3. Severity model (`ropnet.models.severity`) — owner M2

```python
model = SeverityNet(backbone="efficientnet_b3", pretrained=True, emb_dim=256, n_stage_classes=4, drop=0.3, grad_ckpt=False)
out = model(x)   # x float32 [B,3,S,S] (ImageNet-normalised preprocessed RGB)
out["plus_logits"]  # [B,2]  CORN logits: task0 "worse than normal?", task1 "if worse, plus?"
out["rop_logit"]    # [B]
out["stage_logits"] # [B,3]  CORN logits over stage classes 0..3
out["embedding"]    # [B,256]  = Linear(GAP(features)) (no non-linearity, so CAM is exact for the linear heads)
out["features"]     # [B,C,h,w] last feature map (only if return_features=True)
```
All heads are linear on the embedding. Loss masking: a head's loss only uses rows whose label is not -1.

ONNX (`models/release/severity.onnx`), opset 17, dynamic batch: input `image` [N,3,S,S] float32;
outputs `plus_logits` [N,2], `rop_logit` [N,1], `stage_logits` [N,3], `embedding` [N,256], `cam` [N,h,w]
(`cam = relu(sum_c (v0+v1)_c * F_c)` where v_k = W_embᵀ w_plus_k, un-normalised).

Losses (`ropnet.losses.corn_soft`): `corn_soft_loss(logits[B,2], soft[B,3], mask=None)` exactly as CLAUDE.md B5.1;
`corn_probs(logits)->[B,3]`; `expected_rank(probs)`; `vsi_from_probs(probs) = 1 + 4*(p1 + 2*p2)` (equals 1+4*(a+ab));
`vsi_from_logits(logits, temperature=1.0)`; generic `corn_loss(logits[B,K-1], y[B], mask=None)` and `corn_probs_k`.
numpy twins for serving: `ropnet.losses.corn_soft.np_corn_probs(logits, T)`, `np_vsi(probs)`.
`ropnet.losses.seg.dice_bce_loss(logits, target, ignore=None)`.

Calibration (`ropnet.eval.calibration`): `fit_temperature(logits[N,2], soft[N,3]) -> float` (minimises CORN soft NLL on
validation only), stored in `calibration.json`: `{"temperature": T, "fitted_on": "val", "n_val": N, "ece_val_before": x, "ece_val_after": y, "per_external": {dataset: {"ece": e, "n": n}}}`.

## 4. Segmentation models — owner M3

`ropnet.models.unet.build_unet(encoder="efficientnet-b3", in_channels=4, classes=1, encoder_weights="imagenet")`.
- vessel input: 4 channels = ImageNet-normalised preprocessed RGB (3) + green CLAHE scaled to [0,1] (1). Size = `release.json: seg_size`.
- disc / ridge input: 3 channels normalised RGB.
ONNX: `vessel.onnx`, `disc.onnx`, `ridge.onnx`: input `image` [N,C,S,S]; output `prob` [N,1,S,S] (sigmoid applied).

`ropnet.explain.vessel_features.vessel_features(image, mask, disc, radius_factor=2.5, fov=None) -> dict` with keys
`tortuosity_top10, tortuosity_median, width_top20_px, density, branches, roi_px, disc_found` (floats/ints; NaN-free:
use 0.0 and `branches=0` when nothing found). `disc = {"x": float, "y": float, "diameter_px": float, "found": bool}` in
image pixel coordinates of `image`/`mask` (same size). `disc_from_prob(prob, fov) -> disc dict` (fallback: FOV centre,
diameter = 0.12 x FOV width, found=False).
`ropnet.explain.overlays`: `vessel_overlay_png(rgb, prob) -> bytes`, `ridge_overlay_png(rgb, prob) -> bytes`,
`cam_overlay_png(rgb, cam) -> bytes`, `b64(png_bytes) -> str`.

## 5. Safety (`ropnet.safety`) — owner M4

- `quality.quality_scores(rgb_uint8) -> {"blur": float (Laplacian var of green inside FOV), "brightness": float (mean V/L inside FOV, 0-255), "glare": float (fraction of FOV pixels with any channel > 250), "fov_found": bool, "fov_fraction": float}`;
  `quality.quality_check(rgb, thresholds) -> {"ok": bool, "reasons": [str], "scores": {"blur","brightness","glare"}}`.
  thresholds file `quality.json`: `{"blur_min", "brightness_min", "brightness_max", "glare_max", "fov_fraction_min", "tuned_on": str}`.
- `ood.MahalanobisOOD`: `fit(emb, labels)`, `distance(emb)->np.ndarray` (min over class-conditional Gaussians, shared
  shrinkage covariance), `calibrate(val_emb, q=95)`, `save(path_json)`, `load(path_json)`; file `ood.json`.
- `bleeding.BleedingProbe`: MLP on frozen embeddings; `fit`, `predict_proba`, `save/load` as JSON weights (numpy forward
  at serve time); file `bleeding.json` with `{"available": bool, "reason": str, ...weights}`. If < ~50 positive babies,
  `available=false` and bleeding is folded into the OOD flag (documented in `reports/safety.md`).
- `policy.decide(quality, ood, probs, vsi, bleeding_prob, th, rop_prob=None) -> {"code": str, "reasons": [str]}`
  implementing CLAUDE.md B5.6 in that exact order (including the ROP-signs rule `rop_prob >= t_rop -> REFER_REVIEW`,
  skipped when `rop_prob` is `None`); codes `RETAKE, NOT_SURE, REFER_URGENT, REFER_REVIEW, NO_REFERRAL`.
  Rule order (changed 2026-10-29 at the project owner's request): quality fail -> RETAKE; OOD flag -> NOT_SURE;
  max calibrated prob < tau_conf -> NOT_SURE, **except** when P(ROP signs) >= t_rop -> REFER_REVIEW (REFER_URGENT when
  the urgent plus rule also fires) with the ROP-signs reason and a "plus status uncertain" note (a clear ROP finding is no longer hidden behind "not sure"); then the plus
  rules (REFER_URGENT, REFER_REVIEW), the ROP-signs rule, bleeding, otherwise NO_REFERRAL. The ROP-signs reason starts
  with "Signs of ROP" (the web app and the PDF read it for results stored before `severity.rop_flag` existed);
  thresholds file `policy.json`: `{"tau_conf","t_plus","v_urg","t_review","t_rop","t_bleed","target_plus_sensitivity",
  "target_rop_sensitivity","tuned_on"}`.

## 6. Release bundle (`models/release/`) and ML service — owner M4

```
models/release/release.json   {"model_version": "severity-effb3-YYYY.MM.DD", "severity_size": 448, "seg_size": 640,
                               "disc_ridge_size": 512, "files": {...}, "created": ...}
models/release/severity.onnx vessel.onnx disc.onnx ridge.onnx
models/release/calibration.json quality.json ood.json bleeding.json policy.json
models/model_card.json         the ONLY source of numbers shown in the app (generated by scripts/make_model_card.py)
```
Any missing component → that component runs in stub mode; if severity.onnx is missing the whole response has
`"model_version": "STUB"`. Stub outputs are deterministic (seeded by image hash) and never presented as real.

FastAPI (`ropnet.serve.app:app`, port 8000): `GET /health` → `{"status":"ok","mode":"real"|"stub","model_version",
"providers":[...], "components": {"severity": bool, "vessel": bool, "disc": bool, "ridge": bool, "ood": bool, "bleeding": bool}}`;
`GET /model-card` → contents of `models/model_card.json` (or `{"trained": false, "message": "not trained yet"}`);
`POST /v1/analyze` multipart: `image` (jpg/png) + optional form fields `ga_weeks`, `bw_grams`, `pma_weeks`, `camera`
→ exactly the JSON in CLAUDE.md B8 (all keys always present). Extra keys allowed: `severity.stage_probs`,
`severity.rop_prob`, `severity.rop_threshold`, `severity.rop_flag`, top-level `rop_prob`, `timing_ms`, `stub_components`.

ROP signs (stage evidence) inside `severity`, separate from plus disease (a photo can show ROP signs with normal vessels):
- `rop_prob`: probability of ROP signs (ridge or demarcation line) from the severity model's ROP head; `null` without
  that head. Also repeated at the top level.
- `stage_probs`: `{"none","stage1","stage2","stage3"}` from the stage head (`stage3` = stage 3 or worse); `null`
  without that head. A rough estimate shown as supporting evidence only.
- `rop_threshold`: the release policy `t_rop` that the ROP-signs decision rule uses (`policy.json`, tuned on validation
  only); `null` in stub mode, without the ROP head, or when the policy switches the rule off (`t_rop` above 1).
- `rop_flag`: `rop_prob >= rop_threshold` (bool); `null` when either is `null`.
- Key present vs absent: a newer response always carries `rop_threshold` / `rop_flag` (as `null` when no rule applies);
  a result stored before these fields existed has no such keys. The app and the PDF tell the two apart by whether the
  key exists, not only by its value.

ROP-signs wording, identical in the web result panel, the report preview, the PDF and these docs (web
`src/lib/rop.js` `ropSignsView`, API `src/services/report.js` `ropSignsWording`). "Likely" is `rop_prob >= rop_threshold`
(else the stored `rop_flag`; for older results, a decision reason starting with "Signs of ROP"):

| Reading | Decision | Tone | Line shown under it |
|---|---|---|---|
| Signs of ROP: likely (62%) | any | warn | "Stage N — rough estimate (stage head 61%)": N is the stage head's own most likely class (argmax over none / 1 / 2 / 3, 3 = "Stage 3 or worse") with that class's probability; "Stage unclear — specialist to decide" when that class is "none" or there is no stage head |
| Signs of ROP: not detected (4%) | NO_REFERRAL | ok (tick) | "No ROP stage suggested", or nothing when the stage head's own most likely class is a stage |
| Signs of ROP: not detected (5%) | REFER_URGENT, REFER_REVIEW, NOT_SURE | neutral | "Ridge or demarcation line not detected by the model — the specialist still checks the stage" (never "no ROP stage") |
| Signs of ROP: unknown | any (model version `STUB`) | neutral | "Demo mode: no ROP reading" (the stub's placeholder number is not shown) |
| Signs of ROP: unknown (30%) | any (`rop_threshold` present but `null`) | neutral | "No review threshold applies" |
| Signs of ROP: unknown (30%) | any (no `rop_threshold` key: older result) | neutral | "Older result: no threshold stored" |
| Signs of ROP: unknown | any (no `rop_prob`) | neutral | "No reading from this model" |
| Signs of ROP: not read | RETAKE | neutral | "The photo must be retaken first" |

The web panel shows the chance next to the review threshold; when both round to the same whole percent they are shown
with one decimal (e.g. "chance 11.6%, review threshold 12.0%"; more only while they still tie). The PDF falls back to shorter forms of a line only when
it does not fit beside the decision badge (see docs/API.md).

## 7. Backend API (Node, `api/`, port 4000) — owner M4

Base path `/api`. Cookie `rop_token` (httpOnly, sameSite=lax). JSON errors `{ "error": { "code", "message" } }`.
- `POST /api/auth/register {name,email,password}` → `201 {user}` (signed in, role WORKER; `409 EMAIL_TAKEN`);
  `POST /api/auth/login {email,password}` → `{user}`; `POST /api/auth/guest {}` → `{user}` (shared guest account, role
  WORKER; `403 GUEST_DISABLED`); `POST /api/auth/logout`; `GET /api/me` → `{user}`.
- `GET /api/patients?query=` → list with `latestScreening`, `screeningCount`, `imageCount`; `POST /api/patients {babyCode, gaWeeks?, bwGrams?}`;
  `GET /api/patients/:id` → patient + `screenings[]` (each with results + summary decision) + `vsiTrend[] {date, pmaWeeks, vsi}`.
- `POST /api/screenings` multipart: `patientId, pmaWeeks?, camera?, eyes` (JSON array aligned with files), files `images`
  (1–4, jpg/png, ≤10 MB each) → calls ML `POST {ML_URL}/v1/analyze` per image, stores Image + Result, returns screening.
- `POST /api/screenings/:id/images` multipart `image`, `eye?` → adds one photo to an existing session (max 12 current photos;
  `409 SESSION_FULL`), returns `{screening, newImageId}` (the screening workspace adds photos one at a time).
- `POST /api/screenings/:id/images/:imageId/retake` multipart `image` → replaces that image and re-analyses (one-tap retake).
- `GET /api/screenings?limit=&offset=&query=&decision=&from=&to=&patientId=` (history, newest first, with `total`),
  `GET /api/stats` (dashboard counts), `GET /api/screenings/:id`, `GET /api/screenings/:id/report.pdf`,
  `GET /api/images/:imageId` (auth, streams the stored file), `GET /api/model-card` (proxy to ML, fallback file), `GET /api/health`.
- Screening summary decision = highest priority among its images: REFER_URGENT > REFER_REVIEW > NOT_SURE > RETAKE > NO_REFERRAL.
- Every response that carries results includes `disclaimer: "Screening support only. Not a diagnosis."` and `modelVersion`.

## 8. Running without Docker

`docker-compose.yml` (infra/) is provided for machines with Docker. On this machine the native runner
`python scripts/run.py serve` creates the SQLite database `data/app.sqlite` if needed (`npm --prefix api run db:migrate`),
then starts the ML service (uvicorn :8000), the API (:4000) and the web app (vite preview :5173, proxying `/api` → :4000).
Environment: `DATABASE_FILE=data/app.sqlite`, `ML_URL=http://127.0.0.1:8000`, `JWT_SECRET`, `STORAGE_DIR=data/uploads`.

### npm script names (fixed, used by scripts/run.py and the Makefile)
- `api/package.json`: `dev`, `start`, `test`, `lint` (node --check syntax check), `db:migrate` (creates the SQLite tables
  if missing), `db:seed`, `db:clean-test`, `db:reset`.
- `web/package.json`: `dev`, `build`, `preview` (port 5173, proxies `/api` → `http://localhost:4000`), `test` (vitest run),
  `e2e` (Playwright against the running stack, base URL `E2E_BASE_URL` default `http://localhost:5173`), `e2e:mock`
  (Playwright against a mocked API, no backend needed), `lighthouse`, `lint`.
- Python entry points (owned by integration, may not exist yet): `scripts/train_all.py`, `scripts/eval_all.py`,
  `scripts/export_onnx.py`, `scripts/make_model_card.py`, `scripts/build_manifest.py`, `scripts/inspect_datasets.py`,
  `scripts/preprocess_cache.py`, `scripts/seed_demo_images.py`.

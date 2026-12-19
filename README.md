# Vessel-Guided Explainable Deep Learning for ROP Severity Scoring

> **Screening support only. Not a diagnosis.**
> This software is a research prototype. It has no clinical validation and must not be used to make
> treatment decisions. Every result it shows is meant to support, never replace, referral to an ROP specialist.

The screening application is called **RetinaCare** (ROP Screening & Clinical Review Platform): register or choose a baby,
then add, run and review as many retinal photos as needed for that baby in one screening workspace (up to 12 per
session), with a dashboard, baby records, screening history, a models page and PDF reports. See [`docs/WEB.md`](docs/WEB.md).

The binding module interfaces are in [`docs/INTERFACES.md`](docs/INTERFACES.md). Section codes such as B5.1, B8 or
M4.3 in code comments and docs point to the project's internal build specification, which is not part of this
repository.

## Run it on your PC (no training needed)

You can run the app with the trained models in about half an hour. You do not need the datasets or a graphics card.

**What you need first (one time):**

- Windows 10 or 11 (64-bit) or Linux (use `python3` there). macOS is untested.
- About 10 GB of free disk space (most of it is Python packages) and an internet connection for setup.
- [Python 3.11](https://www.python.org/downloads/release/python-3119/). On Windows, tick **Add python.exe to PATH**
  on the first screen of the installer.
- [Node.js 22](https://nodejs.org/en/download) (22.13 or newer).
- [Git](https://git-scm.com/downloads), or use **Code > Download ZIP** on this page instead of step 1.

An NVIDIA graphics card is not needed. Setup uses one if it finds it; otherwise everything runs on the CPU, and each
photo takes a few seconds longer.

**Steps** (in PowerShell on Windows, or a terminal on Linux):

1. Get the code:

   ```powershell
   git clone https://github.com/Rishit-Bansal/RetinaCare.git
   cd RetinaCare
   ```

2. Get the trained models and sample photos. Open the
   [latest release](https://github.com/Rishit-Bansal/RetinaCare/releases/latest), download
   `RetinaCare-models-and-photos-v1.0.0.zip` into the `RetinaCare` folder and extract it there:

   ```powershell
   Expand-Archive RetinaCare-models-and-photos-v1.0.0.zip -DestinationPath .
   ```

   (On Linux: `unzip RetinaCare-models-and-photos-v1.0.0.zip`.) This adds `models/`, `data/` and `sample_photos/`.
   Check that `models/release/severity.onnx` now exists. `models/release/release.json` lists the SHA-256 of every
   model file.

3. Install everything (one time, about 10 to 30 minutes):

   ```powershell
   python scripts/run.py setup
   ```

   Wait until it prints `==> setup complete`. Warnings such as npm "deprecated" lines are normal.

4. Start the app with the demo data:

   ```powershell
   python scripts/run.py demo
   ```

   This starts the ML service (port 8000), the API (port 4000) and the website (port 5173), creates the demo accounts
   and analyses 20 demo photos with the real model. Your browser then opens http://localhost:5173.

5. Sign in with **Continue as guest**, or with the demo account `worker@demo.local` / `Demo#2026` (also
   `specialist@demo.local` and `admin@demo.local`, same password), or click **Create an account**. These accounts
   exist only on your PC. Everything is stored in `data/app.sqlite`.

6. Try it: click **New screening**, register a baby (any code, for example `TEST-01`), add a photo from
   `sample_photos/` and open **Why this result?**. The folder names are the expert labels (see
   `sample_photos/README.txt`).

To stop the app: `python scripts/run.py serve --stop`. To start it again later: `python scripts/run.py serve --background`,
then open http://localhost:5173. `python scripts/run.py status` shows what is running, and the logs are in
`data/run/logs/`.

Without the release download the app still starts, but in stub mode with a "Demo mode - not trained" banner. The
training datasets and checkpoints are not included. To retrain everything, see [All commands](#all-commands) and
[Manual setup steps](#manual-setup-steps).

## What this project is

Retinopathy of prematurity (ROP) is an eye disease of premature babies. Doctors judge the **stage** (changes at the
edge of vessel growth) and the **plus status** (how dilated and tortuous the vessels near the optic disc are:
normal, pre-plus, plus). ICROP3 treats plus as a continuous spectrum, and India has very few ROP specialists for a
large screening population.

This project proposes a **continuous Vascular Severity Index (VSI, 1-9)** for plus status, built only from **public**
datasets, shown together with **measured vessel evidence** (tortuosity, thickness, density), **calibrated
confidence** and **safety flags** (image quality, unusual image, "not sure, please refer"). The VSI is our own index;
it is similar in idea to the i-ROP 1-9 score, not the same score.

**Not claimed:** a new network architecture, state-of-the-art accuracy on any single dataset, or clinical validity.
Everything here is *proposed* and evaluated; where we did not find an improvement, the reports say so.

### Research gaps

| # | Research gap | Proposed response | Evaluation focus |
|---|---|---|---|
| G1 | No open, cross-dataset continuous score identified | Public-data severity scoring | Intermediate severity and unseen datasets |
| G2 | Camera and population shifts | Baby-level splits; hold one dataset out | Indian data and camera-specific performance |
| G3 | Pre-plus ambiguity and expert disagreement | Five-expert soft targets with ordered learning | Representation of borderline cases |
| G4 | Limited measurable vessel explanations | Infant vessel segmentation; tortuosity, thickness, density | Agreement between vessel evidence and score |
| G5 | Uncertain adult transfer and safety | Compare pretraining strategies; calibrate confidence and flags | Unseen-data transfer and failure detection |

### Objectives

| # | Objective | Answers |
|---|---|---|
| O1 | **Open severity scoring:** develop an open severity-scoring approach using public retinal datasets | G1 |
| O2 | **Learning from five doctors:** use all five FARFUM-RoP annotations as soft training targets | G3 |
| O3 | **Vessel-based explainability:** segment retinal vessels and quantify their measurable characteristics | G4 |
| O4 | **Adult retinal data strategies:** compare alternative ways to use adult retinal data for infant analysis | G5 |
| O5 | **Confidence and safety:** handle uncertainty, bleeding, unusual findings and image-quality failures | G5 |
| O6 | **Screening-support application:** a simple report a health worker can use for referral support | Usability |

G2 is handled by the testing method (baby-level splits and leave-one-dataset-out), which applies to every objective.

### Research questions

| RQ | Question | Covered in |
|---|---|---|
| RQ1 | Does a soft-label, ordered, continuous score track expert opinion better than a hard-label classifier, especially for pre-plus? | Module 2 |
| RQ2 | How much does performance drop on unseen datasets and cameras, and which fixes reduce the drop? | Module 1 |
| RQ3 | Do vessel measurements agree with the score, and do they explain its errors? | Module 3 |
| RQ4 | Which use of adult retinal data, if any, helps infant models on unseen data? | Module 2 (with Module 3 for the vessel strategy) |
| RQ5 | Does a "not sure, please refer" option reduce serious errors without excessive referrals? | Module 4 |

## Results

**Results: see `reports/*.md` (generated by scripts).** This README deliberately contains no metric values.
Every number shown anywhere in the project (reports, API, web app, PDF) is read from a file written by an
evaluation script; untrained components show "not trained yet" and stub mode is labelled "Demo mode - not trained".

| Report (generated by `make eval` / `make export`) | Answers |
|---|---|
| [reports/lodo_results.md](reports/lodo_results.md) — leave-one-dataset-out, per camera, fixes for the drop | RQ2, G2, G1 |
| [reports/softlabel_ablation.md](reports/softlabel_ablation.md) — grader soft labels vs majority vote (3 seeds) | RQ1, G3, O2 |
| [reports/explainability.md](reports/explainability.md) — vessel measurements vs the VSI, vessel-only classifier, S3 | RQ3, G4, O3 |
| [reports/adult_data_study.md](reports/adult_data_study.md) — S1 ImageNet vs S4 SimCLR (S2 needs H4), S3 | RQ4, G5, O4 |
| [reports/safety.md](reports/safety.md) — quality, OOD, bleeding, calibration, referral policy | RQ5, G5, O5 |
| [reports/model_card.md](reports/model_card.md) + `models/model_card.json` | the only source of numbers in the app |
| [reports/DATASETS_FOUND.md](reports/DATASETS_FOUND.md) — what the downloads actually contain | B0.4 |

Important data facts that shape the results (from inspection, see `reports/DATASETS_FOUND.md`): FARFUM-RoP images
were graded by 1–3 of its 5 graders; the Czech set has no pre-plus labels and only 3 plus babies; HVDROPDB's public
release has no plus or stage labels; SZEH has no plus labels. Plus-status results therefore rest mainly on FARFUM-RoP.


## All commands

Every `make` target is a thin wrapper around a standard-library Python task runner, so the two columns are
equivalent. Use the right-hand column on machines without GNU make.

| `make` | Without make | What it does |
|---|---|---|
| `make setup` | `python scripts/run.py setup` | `.venv` (uv if available), CUDA 12.8 torch when an NVIDIA GPU is present (else CPU wheels), `ml/requirements.txt`, `pip install -e ml`, `npm ci` in `api/` and `web/`, Playwright Chromium |
| `make gpu-check` | `python scripts/run.py gpu-check` | GPU, VRAM, driver, CUDA; writes `configs/gpu_profile.yaml`; short speed test |
| `make data` | `python scripts/run.py data` | download -> inspect -> manifest -> preprocess cache (missing datasets are skipped and logged in `data/DATASETS_FOUND.md`) |
| `make train` | `python scripts/run.py train` | all training on the local GPU, one model at a time, resumable |
| `make eval` | `python scripts/run.py eval` | LODO, soft-label ablation, explainability, adult-data study, safety -> `reports/` |
| `make export` | `python scripts/run.py export` | ONNX release bundle (`models/release/`) + model cards |
| `make serve` | `python scripts/run.py serve` | Docker Compose if Docker is installed, otherwise the native stack (below) |
| `make e2e` | `python scripts/run.py e2e` | Playwright on the running stack |
| `make demo` | `python scripts/run.py demo` | make sure the stack runs, `db:clean-test`, seed demo data (`SEED_RESET_DEMO=1` when the ML service is in real mode), open http://localhost:5173 |
| `make test` | `python scripts/run.py test` | Python + API + web unit tests |
| `make lint` | `python scripts/run.py lint` | ruff (or a syntax check) + API/web lint |
| `make status` | `python scripts/run.py status` | which services are up |
| `make clean` | `python scripts/run.py clean` | build outputs and caches (never raw data, the manifest, models or reports) |
| `make human-steps` | `python scripts/check_human_steps.py` | which manual setup steps (H1-H6) are done |

Useful options:

- `python scripts/run.py --dry-run <target>` (or `make <target> DRY_RUN=1`) prints every command without running it.
- Extra arguments are forwarded: `make train ARGS="--only severity"` = `python scripts/run.py train --only severity`.
- `python scripts/run.py serve --background` / `serve --stop` (or `make serve-bg` / `make stop`) run the stack detached;
  the pid file is `data/run/stack.json` and logs go to `data/run/logs/`.
- `python scripts/run.py test python -- -k corn` forwards pytest arguments; `test api web` runs a subset.
- `python scripts/run.py --help` and `python scripts/run.py <target> --help` list all options.

**GNU make on Windows** (no admin rights needed): `winget install --id ezwinports.make -e --scope user`.
Without it, `python scripts/run.py <target>` is the exact equivalent of `make <target>`.

A typical first run on a new laptop:

```bash
python scripts/run.py setup
python scripts/check_human_steps.py     # which manual setup steps are left (H1-H6)
python scripts/run.py gpu-check
python scripts/run.py data
python scripts/run.py train             # long; resumable, safe to stop and restart
python scripts/run.py eval
python scripts/run.py export
python scripts/run.py demo
```

## Manual setup steps

`python scripts/check_human_steps.py` reports each step as done / partial / not done, prints a table
(`--json` for JSON) and writes `data/interim/human_steps.json`. It always exits 0 unless `--strict` is given;
`--online` also checks Kaggle access.

| # | Task | Why |
|---|---|---|
| H1 | Free Kaggle account, accept the dataset terms, place `kaggle.json` in `~/.kaggle/` | The Czech ROP set is hosted on Kaggle (data only; no Kaggle GPU) |
| H2 | (Optional) Accept the APTOS 2019 competition rules (sign in on kaggle.com, open the competition, "Join Competition") | Adult images for self-supervised pretraining and the adult OOD set. **Done** (rules accepted 2026-10-26; Kaggle asks for phone verification first). Without it the other adult sets (DRIVE, STARE, CHASE_DB1, HRF, FIVES) are used. After accepting, `python scripts/run.py data` downloads APTOS and `python scripts/run.py train` re-runs the four SimCLR (S4) pretrainings and their fine-tunes automatically (finished runs whose adult pool lacks APTOS are moved to `models/runs/_superseded/`) |
| H3 | Register on the DRIVE challenge site (drive.grand-challenge.org: sign in, join the challenge) and put DRIVE into `data/raw/adult/drive/` | Registration required. **Done:** the official copy (identical to the public Kaggle mirror used before, byte for byte) is in place; without it `make data` falls back to the mirror. The checker reports DONE only for an official copy (a human-provided folder without the downloader's `archives/` marker) and PARTIAL for the mirror |
| H4 | (Optional) Request the RETFound weights: sign in on huggingface.co, accept the access form of `YukunZhou/RETFound_mae_natureCFP` (linked from the official RETFound_MAE GitHub), download `RETFound_mae_natureCFP.pth`, then run `python scripts/fetch_retfound.py` (or set `RETFOUND_WEIGHTS`) | Adult-data strategy S2. **Done** (access granted 2026-10-26; the 3.95 GB file is the MAE pretraining checkpoint, encoder + decoder + optimizer state; `models/pretrained/RETFound_mae_natureCFP.json` records its SHA-256). `make train` then runs 8 extra LODO fine-tunes (ViT-L/16 at 224 px, first 12 blocks frozen to fit 8 GB, about 4-5 h): RETFound vs the same ViT-L with MAE ImageNet weights. Without the weights S1, S3 and S4 still run |
| H5 | (Optional) Arrange Macretina access -> `data/raw/macretina/` | Second Indian test set. **Done:** the paper's Data Availability statement links a figshare item (CC BY 4.0) whose server rejects scripted downloads; download `Macretina.zip` in a browser into `data/raw/macretina/archives/` and run `python scripts/run.py data` |
| H6 | Install the NVIDIA driver, then run `make gpu-check` | All training runs on the laptop GPU |

## Data

Only public datasets are used; formats were inspected, not assumed, and are documented in
`data/DATASETS_FOUND.md` (generated by `scripts/inspect_datasets.py`; the copy in this repository is
[`reports/DATASETS_FOUND.md`](reports/DATASETS_FOUND.md)).

- **Infant (CORE):** FARFUM-RoP (Iran, RetCam Shuttle, per-grader plus grades), Czech RIDIRP (Ostrava; three cameras),
  HVDROPDB v3 (Pune, India; RetCam and 3nethra Neo; segmentation masks), SZEH (Shenzhen; stages).
- **Infant (external test only):** Macretina (Indore, India; 3nethra Neo): ridge present / absent images, vessel
  traces and optic-disc boxes. Every Macretina row is marked as test data, so no model, threshold or calibration
  ever sees it; it is reported as a second unseen Indian test set in the LODO, adult-data, explainability and
  safety reports.
- **Adult (vessels and robustness only):** DRIVE, STARE, CHASE_DB1, HRF, FIVES. Adult images are never labelled
  "no ROP" and never used as negatives for severity training.
- Findings that shape the protocol: FARFUM-RoP images were each graded by a subset of the five graders, so soft labels
  are vote shares over the graders who graded each image; the Czech release has no pre-plus grade and few
  haemorrhage-positive babies, so bleeding is folded into the unusual-image (OOD) flag; the public HVDROPDB release
  has no plus or stage labels.
- **Leave-one-dataset-out tasks:** plus status: FARFUM-RoP, Czech; ROP vs normal: FARFUM-RoP, Czech, HVDROPDB, SZEH;
  stage: Czech, SZEH. Splits are by baby (70/15/15, seed 42) and the held-out dataset is never used for training or
  pretraining.

## Laptop GPU training

`make gpu-check` (`scripts/check_gpu.py`) verifies CUDA, prints the GPU, VRAM and driver, picks a profile, writes
`configs/gpu_profile.yaml` and runs a short speed test that estimates epoch times.

| Profile | Free VRAM | Severity | U-Nets | SimCLR |
|---|---|---|---|---|
| small | 4-5 GB | 384 px, batch 4, accumulate 6, gradient checkpointing | 512 px, batch 2, accumulate 4 | 224 px, batch 32, ResNet-18 |
| medium | 6-7 GB | 448 px, batch 8, accumulate 3 | 640 px, batch 4, accumulate 2 | 256 px, batch 64 |
| large | 8 GB+ | 512 px, batch 12, accumulate 2 | 768 px, batch 4 | 256 px, batch 128 |

- **Resume:** every run checkpoints each epoch; `make train` passes `--resume`, so stopping (Ctrl+C, sleep, power
  loss) and running it again continues where it stopped. `python scripts/run.py train --no-resume` starts fresh.
- **Out of memory:** the batch is halved and gradient accumulation doubled automatically.
- **Temperature:** GPU temperature is logged; if it stays above 87 °C training pauses between epochs. Keep the laptop
  on a hard surface and plugged in; overnight runs are expected.
- **Order (one model at a time):** vessel stages 1-2 -> severity baseline -> Frangi pseudo-labels -> soft-label
  severity -> SimCLR.
- Mixed precision and `cudnn.benchmark` are always on; preprocessing is cached in `data/processed/`.
- Windows: native CUDA PyTorch (CUDA 12.8 wheels, required for RTX 50-series GPUs) or WSL2.

## Running the app

### With Docker

```bash
make serve        # = docker compose -f infra/docker-compose.yml up --build
```

Services: `ml-service` (FastAPI + ONNX Runtime CPU, 8000), `api` (Node/Express with a SQLite database file on
the `db` volume, 4000) and `web` (nginx serving the SPA and proxying `/api`, http://localhost:5173). `models/` is
mounted read-only, so a newly exported release bundle needs no image rebuild. `python scripts/run.py serve` sets
`JWT_SECRET` automatically; when calling `docker compose` yourself, export `JWT_SECRET` first.

### Without Docker (native mode)

When Docker is not installed, `python scripts/run.py serve` starts the same stack natively
(`docs/INTERFACES.md` section 8):

1. `npm --prefix api run db:migrate` creates the SQLite database `data/app.sqlite` if needed (no database server);
2. the ML service: `uvicorn ropnet.serve.app:app --host 127.0.0.1 --port 8000` (set `ROP_DEVICE=cpu` to keep it
   off the GPU, e.g. while training);
3. the API: `npm --prefix api run start` (port 4000; plain JavaScript, no build step);
4. the web app: `npm --prefix web run build && npm --prefix web run preview` (port 5173, proxies `/api`).

It waits for each health check, prints the URLs, streams logs prefixed with `[ml]`, `[api]`, `[web]`
(also written to `data/run/logs/`) and stops everything cleanly on Ctrl+C (process trees on Windows, process
groups on Linux/macOS). Use `--background` / `--stop` to detach, `--no-build` to skip the builds and `status`
to see which services are up. Environment: `DATABASE_FILE=data/app.sqlite`,
`ML_URL=http://127.0.0.1:8000`, `STORAGE_DIR=data/uploads`, `JWT_SECRET` (generated once into
`data/run/jwt_secret` if not set). The ML service URL is deliberately `127.0.0.1`, not `localhost`: on Windows
`localhost` is tried over IPv6 (`::1`) first, which adds about 2 s to every request to a service bound to IPv4.

### Demo data

`python scripts/run.py demo` (`make demo`) starts the stack in the background if it is not already up, then:

1. `npm --prefix api run db:clean-test` removes records left behind by tests (skipped when `api/package.json`
   has no such script);
2. `npm --prefix api run db:seed` creates the demo users, patients and screenings. When the ML service reports
   `"mode": "real"` in `/health`, the runner passes `SEED_RESET_DEMO=1`, so old demo screenings are deleted and
   regenerated from the current release bundle; in stub mode existing demo screenings are kept.

`python scripts/run.py --dry-run demo` prints these commands without running them, also when the stack is
already running. Demo login: `worker@demo.local` / `Demo#2026`, or use **Create an account** on the sign-in page
(new accounts are health workers; `ALLOW_SIGNUP=false` turns sign-up off), or **Continue as guest** to look around
with a shared guest account that sees all records (`ALLOW_GUEST=false` turns it off; it is off by default in production).

Without `models/release/severity.onnx` the ML service runs in **stub mode**: responses carry
`"model_version": "STUB"` and the app shows a "Demo mode - not trained" banner. Stub outputs are never presented as
real results.

### Testing the model with your own uploads

Only upload **held-out test photos**: most photos in the raw dataset folders (for example SZEH `Stage1`-`Stage3`) were
used for training, which makes the app look better than it is.

```bash
python scripts/export_test_images.py     # data/test_images/<dataset>/<true label>/ + labels.csv (hard links)
python scripts/evaluate_app.py           # sends them to the running ML service; decisions per true label + AUCs
```

Folder names are each dataset's own labels: plus status for FARFUM-RoP and Czech, stage for SZEH, ROP vs no ROP for
HVDROPDB and Macretina. The severity score (VSI) is about **plus disease**. The referral rules also include an
**ROP-signs rule**: when the model's ROP-signs probability reaches `t_rop` (tuned on validation photos only so that at
least 95% of validation photos with ROP are referred), the photo is sent for specialist review even without plus
signs. The ROP-signs probability and stage estimate are shown under "Why this result?", and the **Ridge** view
outlines a detected ridge in magenta (or says "No ridge found by the ridge model"). `--per-folder 0` evaluates every test photo; the full evaluation with
confidence intervals is in `reports/*.md`.

## Repository layout

```
RetinaCare/
├── Makefile             B11 targets -> scripts/run.py
├── configs/             YAML configs (datasets, preprocessing, splits, explainability, label maps, GPU profile)
├── scripts/             run.py (task runner), check_human_steps.py, data / train / eval / export entry points
├── data/                (gitignored) raw/ interim/ processed/ run/ uploads/ app.sqlite
├── ml/ropnet/           data/ preprocess/ models/ losses/ train/ eval/ explain/ safety/ serve/
├── ml/tests/            pytest unit tests (synthetic data only)
├── models/              (gitignored) checkpoints, release bundle, model_card.json (release bundle: GitHub Releases)
├── reports/             generated reports (no hand-typed numbers)
├── api/                 Node 22 + Express, plain JavaScript, SQLite (node:sqlite)
├── web/                 React 18 + Vite, plain JavaScript (JSX) + plain CSS
├── infra/               Dockerfiles, docker-compose.yml, nginx.conf
└── .github/workflows/   CI (Python CPU tests, API, web + Playwright/axe, infra checks)
```

## Licences and data rules

- **Code:** copyright 2026 Rishit Bansal, under the GNU Affero General Public License v3.0 ([`LICENSE`](LICENSE)).
  You may use, change and share it. If you share a changed version, or run one as a website or service, you must
  publish its source code under the same licence.
- **Trained models** (the download on the GitHub Releases page): CC BY-NC 4.0, non-commercial research and teaching
  only. **Sample and demo photos** keep their original dataset licences. See [`MODEL_LICENSE.md`](MODEL_LICENSE.md).
- **No images or weights in git.** `data/` and `models/` are gitignored; the Docker images never contain data or
  weights. The released models and a few sample photos are a separate download on the Releases page.
- The **Czech RIDIRP set is used for non-commercial research only**; Kaggle terms apply to everything downloaded
  from Kaggle. Each dataset's licence is recorded in [`reports/DATASETS_FOUND.md`](reports/DATASETS_FOUND.md).
- **Before any real deployment**, set your own `JWT_SECRET` and turn off guest sign-in (`ALLOW_GUEST=false`); see
  `api/.env.example`. The demo accounts and their password are for local testing only.
- Adult images are never "no ROP" negatives. The held-out test dataset is never used for training or pretraining.
- Wording: we say "not identified" or "we did not find", never "does not exist", and make no claims of superiority.
- Screening support only. Not a diagnosis.

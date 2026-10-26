# Backend API (`api/`)

Node.js 22 + Express 5 + TypeScript (strict) + Prisma 6 + PostgreSQL. Module 4 (M4.3) of `CLAUDE.md`;
the binding contract is `docs/INTERFACES.md` §7–§8.

> **Screening support only. Not a diagnosis.** Every response that carries results includes
> `"disclaimer": "Screening support only. Not a diagnosis."` and `"modelVersion"`. When the results come from the
> untrained stub models (`modelVersion` = `"STUB"`), the response also has `"demoMode": true` and the PDF report is
> marked "DEMO MODE — NOT TRAINED". The API never computes or invents metrics; the only numbers it shows are stored
> per-image model outputs and the model card written by the evaluation scripts (`models/model_card.json`).
> Every response (including errors, 404s, health and PDFs) also carries the header
> `X-Disclaimer: Screening support only. Not a diagnosis.` (one middleware in `src/app.ts`), and error bodies,
> `POST /api/auth/login` and `GET /api/me` include the `"disclaimer"` field.

## Run locally (no Docker, no system PostgreSQL)

All commands run inside `api/` (quote the repository path: it contains spaces).

```bash
npm install                 # also installs the embedded PostgreSQL binaries (embedded-postgres, windows-x64)
npx prisma generate
npm run db:start            # terminal 1: PostgreSQL on :5433, data in ../data/pg (Ctrl+C stops it cleanly)
npm run db:migrate          # terminal 2: prisma migrate deploy (applies api/prisma/migrations)
npm run db:seed             # demo users + patients (+ demo screenings, see below)
npm run dev                 # API on http://localhost:4000/api (tsx watch)
```

Production-style: `npm run build && npm start` (runs `dist/index.js`).

| Script | What it does |
|---|---|
| `dev` | `tsx watch src/index.ts` |
| `build` | `tsc -p tsconfig.build.json` → `dist/` |
| `start` | `node dist/index.js` |
| `test` | Jest + Supertest (starts its own throw-away PostgreSQL, see "Tests") |
| `db:start` | Embedded PostgreSQL in the foreground on port 5433, data dir `../data/pg`. First run: `initdb`. Every run: creates role/password `rop`/`rop` and databases `rop` and `rop_test` if missing. Idempotent (adopts a server already running on that data dir). Ctrl+C / SIGINT / SIGTERM / SIGBREAK → `pg_ctl stop -m fast`. Options: `-- --port N --data-dir DIR --no-foreground` |
| `db:stop` | Cleanly stops the server running on `../data/pg` (e.g. from another terminal or a supervisor such as `scripts/run.py`; on Windows a supervisor can also send CTRL_BREAK) |
| `db:migrate` | `prisma migrate deploy` with the validated `DATABASE_URL` (works without a `.env`) |
| `db:seed` | `prisma/seed.ts` (idempotent) |
| `db:clean-test` | `scripts/clean-test.ts`: deletes test leftovers from the dev database: patients whose `babyCode` starts with `E2E-` (Playwright real-stack flow) or `REVIEW-` (manual review runs), with their screenings and stored photo / overlay files. Demo babies are never touched |
| `lint` | `tsc --noEmit` over `src/`, `scripts/`, `prisma/` and `tests/` |

PostgreSQL superuser of the embedded cluster: `postgres` / `postgres` (localhost only, local development only).

## Configuration (environment, validated with zod)

Copy `api/.env.example` to `api/.env` if you need to change anything; all values have local defaults. Relative paths are
resolved against the **repository root**.

| Variable | Default | Notes |
|---|---|---|
| `NODE_ENV` | `development` | `production` requires `JWT_SECRET` and turns on secure cookies |
| `PORT` | `4000` | |
| `DATABASE_URL` | `postgresql://rop:rop@localhost:5433/rop` | |
| `ML_URL` | `http://127.0.0.1:8000` | FastAPI ML service (127.0.0.1 rather than localhost avoids a ~2 s IPv6-first lookup on Windows) |
| `ML_TIMEOUT_MS` | `120000` | per image |
| `JWT_SECRET` | dev-only default + warning | ≥ 16 characters |
| `JWT_TTL_HOURS` | `12` | session lifetime |
| `STORAGE_DIR` | `data/uploads` (= `../data/uploads` from `api/`) | photos and overlay PNGs |
| `MODEL_CARD_PATH` | `models/model_card.json` | model-card fallback |
| `DEMO_IMAGES_PATH` | `data/interim/demo_images.json` | seed input |
| `CORS_ORIGIN` | `http://localhost:5173` | comma-separated list; credentials allowed |
| `COOKIE_SECURE` | `true` only in production | |
| `LOG_LEVEL` | `info` (`silent` in tests) | pino |
| `RATE_LIMIT_WINDOW_MS` / `RATE_LIMIT_MAX` | 15 min / 1000 | general limit per IP |
| `LOGIN_RATE_LIMIT_MAX` | `10` | failed sign-ins per IP per window → `429 RATE_LIMITED` |
| `TRUST_PROXY` | unset (false) | Express `trust proxy`; the client IP for rate limits/audit is the TCP peer unless set. Set `1` behind one reverse proxy that appends `X-Forwarded-For` (nginx); never trust it when clients can reach the API directly or through the Vite proxy (which forwards client headers unchanged) |

## Demo accounts (DEMO ONLY)

Created by `npm run db:seed`. **For local demos only — never deploy these accounts.** The password is re-set on every
seed run.

| E-mail | Role | Password |
|---|---|---|
| `worker@demo.local` | WORKER | `Demo#2026` |
| `specialist@demo.local` | SPECIALIST | `Demo#2026` |
| `admin@demo.local` | ADMIN | `Demo#2026` |

Demo patients: one per `babyCode` in `data/interim/demo_images.json` (GA / BW taken from that file); if the file is
missing or empty, three placeholder babies `DEMO-001`…`DEMO-003` without clinical values. Once the file lists babies,
placeholder babies left from an earlier run are removed (only those without screenings).

Demo screenings are created **only** from the images listed in `data/interim/demo_images.json` (written by
`scripts/seed_demo_images.py`, external-test images only), analysed by the **running** ML service, so every stored
result is a real model output (or a clearly labelled STUB output). Format (paths relative to the repo root):

```json
[{"path": "data/...", "babyCode": "HV-0001", "eye": "OD", "pmaWeeks": 36, "camera": "neo",
  "gaWeeks": 30, "bwGrams": 1200, "source": "hvdropdb test split", "date": "2026-01-31"}]
```

Entries with the same baby, PMA, camera (and optional `date`) form one screening (≤ 4 photos each). Without `date`,
visits are spaced one week per PMA week, the latest PMA being "today". If the file or the ML service is missing, the
seed creates users and patients only and prints why. Re-running skips images already seeded (same MD5 for the same baby).
Whenever demo screenings are replaced (`SEED_RESET_DEMO=1`, or STUB results once the ML service runs real models), their
stored photo and overlay files are deleted with the rows (`deleteScreeningsWithFiles` in `prisma/seed.ts`), so no files
are orphaned.

## Conventions

- Base path `/api`; JSON bodies; dates are ISO 8601 strings.
- Session: httpOnly cookie `rop_token` (JWT HS256, `SameSite=Lax`, `Secure` in production). `Authorization: Bearer <jwt>`
  is also accepted for scripted clients.
- Errors: `{ "error": { "code": "SOME_CODE", "message": "Human readable", "details"?: [...] }, "disclaimer": "Screening support only. Not a diagnosis." }`.
  Common codes: `VALIDATION_ERROR` (400), `UNAUTHORIZED` (401), `FORBIDDEN` (403), `NOT_FOUND` (404), `CONFLICT` /
  `BABY_CODE_EXISTS` / `IMAGE_REPLACED` (409), `FILE_TOO_LARGE` (413), `UNSUPPORTED_MEDIA_TYPE` (415),
  `IMAGE_REJECTED` (422), `RATE_LIMITED` (429), `ML_ERROR` / `ML_BAD_RESPONSE` / `ML_UNAVAILABLE` / `ML_TIMEOUT` (502).
- Roles: `WORKER` and `SPECIALIST` can register babies and screen; `ADMIN` can do everything (including `/api/audit`).
  All routes except `POST /api/auth/login`, `POST /api/auth/logout` and `GET /api/health` require a session.
- Security: helmet headers, CORS restricted to `CORS_ORIGIN`, rate limits (stricter on failed sign-ins), uploads checked
  by declared MIME **and** magic bytes, storage keys validated against path traversal, secrets redacted from logs.
- Audit log (`AuditLog` table): `auth.login`, `auth.login_failed`, `auth.logout`, `patient.create`, `screening.create`,
  `screening.retake`, `report.download`, `seed.screening` (with user, entity, metadata and client IP).

### Result envelope

```json
{ "disclaimer": "Screening support only. Not a diagnosis.", "modelVersion": "severity-effb3-2026.10.01" }
```

`modelVersion` is the newest result's version (or `null` when the response holds no results); `"demoMode": true` is added
when any included result has `modelVersion` `"STUB"`.

## Endpoints

### Auth

| Method & path | Body | Response |
|---|---|---|
| `POST /api/auth/login` | `{ "email", "password" }` | `200 { "user", "disclaimer" }` + `Set-Cookie: rop_token=…`; `401 INVALID_CREDENTIALS`; `429 RATE_LIMITED` |
| `POST /api/auth/logout` | — | `200 { "ok": true }`, clears the cookie (idempotent; works with an expired session) |
| `GET /api/me` (alias `GET /api/auth/me`) | — | `200 { "user", "disclaimer" }` / `401` |

`user` = `{ id, email, name, role, createdAt }` (never the password hash).

### Patients (babies)

| Method & path | Notes |
|---|---|
| `GET /api/patients?query=&limit=50` | Case-insensitive search on `babyCode`. `{ patients: [{ id, babyCode, gaWeeks, bwGrams, createdAt, createdBy, latestScreening }], disclaimer, modelVersion }`; most recently screened first. `latestScreening` is a full screening object or `null`. |
| `POST /api/patients` | `{ babyCode (1–64 chars: letters, digits, space . _ / -), gaWeeks? (20–45), bwGrams? (200–7000) }` → `201 { patient }`; duplicate code → `409 BABY_CODE_EXISTS` |
| `GET /api/patients/:id` | `{ patient: {…, latestScreening}, screenings: [screening…] (newest first), vsiTrend: [{ screeningId, date, pmaWeeks, vsi, eye }] (oldest first), disclaimer, modelVersion, demoMode? }` |

`vsiTrend`: one point per screening = the highest VSI among its current photos, ignoring photos that failed the quality
check (`RETAKE`), photos flagged as unusual (`ood.flag`) and missing VSI values.

### Screenings

`POST /api/screenings` — `multipart/form-data`:

| Field | Required | Notes |
|---|---|---|
| `patientId` | yes | |
| `images` | yes, 1–4 files | JPEG/PNG only (declared type and magic bytes), ≤ 10 MB each |
| `eyes` | no | JSON array aligned with the files, e.g. `["OD","OS"]` (also `unknown`; comma list accepted). Default `UNKNOWN` |
| `pmaWeeks` | no | 22–70 |
| `camera` | no | e.g. `retcam3`, `retcam_envision`, `retcam_shuttle`, `phoenix_icon`, `neo`, `unknown` |
| `date` | no | visit date `yyyy-mm-dd` or ISO date-time (not in the future); default now |

For each image the API calls `POST {ML_URL}/v1/analyze` (multipart `image` + `ga_weeks`, `bw_grams` from the baby,
`pma_weeks`, `camera`) one after another, then stores the original photo and the overlay PNGs (`vessels`, `ridge`,
`gradcam`, decoded from the ML response's base64) through the storage interface and writes `Screening` + `Image` +
`Result` rows in one transaction. The database keeps only storage keys, never base64 blobs. All ML calls happen
before anything is written: if any call fails, the response is `502` (`422 IMAGE_REJECTED` when the ML service refuses
the photo itself, e.g. it cannot be decoded) and **nothing** is stored (no rows, no files).

`summaryDecision` = highest priority among the screening's current photos:
`REFER_URGENT > REFER_REVIEW > NOT_SURE > RETAKE > NO_REFERRAL` (unknown codes count as `NOT_SURE`).

Response `201`:

```json
{
  "screening": {
    "id": "…", "patientId": "…", "patient": { "id": "…", "babyCode": "…", "gaWeeks": 30, "bwGrams": 1300 },
    "pmaWeeks": 36, "camera": "neo", "date": "…", "createdAt": "…",
    "operator": { "id": "…", "name": "…", "email": "…", "role": "WORKER" },
    "summaryDecision": "REFER_REVIEW", "modelVersion": "…", "demoMode": false,
    "reportUrl": "/api/screenings/…/report.pdf",
    "images": [{
      "id": "…", "slot": 0, "eye": "OD", "originalName": "…", "mime": "image/png", "sizeBytes": 123, "md5": "…",
      "url": "/api/images/…", "createdAt": "…",
      "result": {
        "id": "…", "modelVersion": "…", "demoMode": false, "vsi": 5.6,
        "probs": { "normal": 0.2, "preplus": 0.45, "plus": 0.35 },
        "decision": { "code": "REFER_REVIEW", "reasons": ["…"] },
        "severity": { "vsi": 5.6, "probs": {…}, "label": "preplus", "confidence": 0.45, "calibrated": true },
        "quality": { "ok": true, "reasons": [], "scores": {…} },
        "ood": { "flag": false, "distance": 8.2, "threshold": 20.4 },
        "bleeding": { "prob": null, "available": false },
        "evidence": {
          "vessel_features": { "tortuosity_top10": 1.23, "tortuosity_median": 1.05, "width_top20_px": 5.4, "density": 0.08, "branches": 42 },
          "disc": { "x": 210.5, "y": 220.1, "diameter_px": 54.2 },
          "overlays": { "vessels": "/api/images/…/overlays/vessels", "ridge": null, "gradcam": "/api/images/…/overlays/gradcam" }
        },
        "createdAt": "…"
      }
    }]
  },
  "disclaimer": "Screening support only. Not a diagnosis.",
  "modelVersion": "…"
}
```

(The numbers above are placeholders showing the shape, not results.)

| Method & path | Notes |
|---|---|
| `GET /api/screenings?limit=20&patientId=` | Recent screenings, newest first: `{ screenings: [...], disclaimer, modelVersion }` (limit 1–100) |
| `GET /api/screenings/:id` | `{ screening, disclaimer, modelVersion, demoMode? }` |
| `POST /api/screenings/:id/images/:imageId/retake` | multipart `image` (+ optional `eye`). Re-analyses the new photo, keeps the slot (and eye unless given), marks the old image `replacedAt` (kept for the audit trail, still streamable) and recomputes `summaryDecision`. `200 { screening, replacedImageId, newImageId, disclaimer, modelVersion }`; ML failure → `502` and nothing changes; already replaced → `409 IMAGE_REPLACED` |
| `GET /api/screenings/:id/report.pdf[?inline=1]` | A4 PDF, one page per screening (see below). `Content-Disposition: attachment` (or `inline`), headers `X-Model-Version`, `X-Disclaimer`, `X-Demo-Mode` |

### Images

| Method & path | Notes |
|---|---|
| `GET /api/images/:imageId` | Streams the stored original (auth required; `Cache-Control: private`) |
| `GET /api/images/:imageId/overlays/:kind` | `kind` = `vessels` \| `ridge` \| `gradcam`; `404` when the ML service did not produce that overlay |

### Model card, health, audit

| Method & path | Notes |
|---|---|
| `GET /api/model-card` | Proxies `GET {ML_URL}/model-card`. If the ML service is unreachable or has no card (`trained: false`), reads `models/model_card.json`; otherwise `{ "trained": false, "message": "not trained yet" }`. Adds `disclaimer`; header `X-Model-Card-Source: ml \| file \| none` |
| `GET /api/health` | Public. `{ status: "ok" \| "degraded" \| "error", db: { ok }, ml: { reachable, mode, model_version, components }, mode, modelVersion, demoMode, disclaimer, time }`. `503` when the database is down; `degraded` (200) when the ML service is unreachable |
| `GET /api/audit?limit=100&action=` | ADMIN only: recent audit entries |

## PDF report

`pdfkit`, A4, one page per screening, bundled DejaVu Sans TTF (npm `dejavu-fonts-ttf`) so Unicode renders:

- Header: project name, "ROP screening report", the disclaimer in a red box, a "DEMO MODE — NOT TRAINED" banner for
  STUB results, baby code, gestational age, birth weight, postmenstrual age, date, operator, camera, number of photos and
  the summary decision badge.
- One block per photo: decision badge in words + colour + symbol (▲ refer urgently, ● refer for review, ? not sure,
  ↻ retake, ✓ no referral; white text on fills that all reach WCAG AA ≥ 4.5:1, amber is #975A16, checked in
  `tests/unit.test.ts`), VSI 1–9 gauge with normal (1–3) / pre-plus (3–7) / plus (7–9) display zones (the zones of the
  nearest grade anchor 1 / 5 / 9; referral decisions come from the ML policy, not from these zones), class probabilities,
  confidence (calibrated or not), photo quality with reasons, unusual-image flag with distance and threshold, bleeding
  probability (or "probe not available — covered by the unusual-image flag"), "why this result" reasons, vessel
  measurements (tortuosity top-10 and median, width of the widest 20 %, density, branches) and thumbnails of the photo and
  the vessel overlay.
- Footer: model version, "DEMO MODE — NOT TRAINED" for STUB results, generation time, screening id, disclaimer again.

## Storage

`src/storage` defines a small S3-compatible interface (`put`, `get`, `stream`, `delete`, `exists`). `LocalStorage`
(complete) stores objects under `STORAGE_DIR` with keys like `screenings/<screeningId>/<imageId>/original.png` and
`…/overlay-vessels.png` (atomic writes, traversal-safe keys). `S3Storage` is a placeholder behind the same interface.

## Database

Prisma schema `api/prisma/schema.prisma`, initial migration `api/prisma/migrations/20261025000000_init`:
`User`, `Patient`, `Screening`, `Image` (with `slot` and `replacedAt` for retakes), `Result` (one per image: `vsi`,
`probs`, `decision`, `reasons`, `evidence` (vessel features, disc, overlay storage keys), `quality`, `ood`, `bleeding`,
`severity`, `modelVersion`, `rawResponse` with overlays replaced by `storage:<key>`), `AuditLog`.

## Tests

`npm test` (Jest + Supertest + ts-jest). `tests/globalSetup.ts` starts a throw-away embedded PostgreSQL on port 5434
(or a free port) in a temporary directory, applies the migrations with `prisma migrate deploy`, and
`tests/globalTeardown.ts` stops it and deletes the directory. The ML service is replaced by a tiny Express server
(`tests/helpers/fakeMl.ts`) returning a fixture B8 response, HTTP 500, a contract-breaking body, or failing on the N-th
call. Test images are generated in memory (no dataset images). Covered: login success/failure and cookie flags, auth
required on every protected route, roles, patient create/list/search/detail with VSI trend, screenings with 1 and 4
images, rejection of 0 / 5 images, wrong MIME, disguised content and > 10 MB, ML failures → 502 with nothing stored,
summary-decision priority, retake (incl. failure and double retake), image and overlay streaming, PDF validity
(`%PDF`, one page, disclaimer text, DEMO MODE for STUB), model-card proxy and fallbacks, health, audit entries, login
rate limiting, seed (users, placeholder babies, screenings only from `demo_images.json`, idempotency).

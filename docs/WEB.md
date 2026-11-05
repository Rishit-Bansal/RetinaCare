# Web app (Module 4, CLAUDE.md B10)

React 18 + Vite 6 with plain JavaScript (`.jsx` / `.js`) and plain CSS, plus React Router 6. That is the whole runtime:
no UI kit, no CSS framework, no data-fetching or animation library. Dialogs, tabs, switches and disclosures are native
HTML elements with the right ARIA; motion is CSS transitions and keyframes; the VSI gauge, trend chart and icons are
hand-written SVG; uploads use the browser's own drag-and-drop and `<input type="file">`. Inter is self-hosted
(`public/fonts/*.woff2` with an `@font-face` rule, no Google Fonts requests). Everything lives in `web/`.

**Screening support only. Not a diagnosis.** The disclaimer is in the app-shell footer on every screen and in the
body of every result view (screening workspace), the report, the dashboard, the baby pages and the sign-in screen.

## How to run

All commands run inside `web/` (`npm install` first; Playwright also needs `npx playwright install chromium`).

| Script | What it does |
|---|---|
| `npm run dev` | Vite dev server on http://localhost:5173, proxies `/api` → `http://localhost:4000` (override with `API_PROXY_TARGET`). |
| `npm run dev:mock` | Dev server with the **mock API** (an in-memory JavaScript module, no backend needed). |
| `npm run build` | Production build to `dist/` (writes `.vite/manifest.json` for the size check). |
| `npm run build:mock` | Same, in mock mode, to `dist-mock/`. |
| `npm run preview` | `vite preview` of `dist/` on port 5173 with the `/api` proxy (used by `scripts/run.py serve`). |
| `npm run size` | Bundle budget: fails if the main bundle (entry + static imports + CSS) is over 200 KB gzip. |
| `npm test` | Vitest + Testing Library unit tests (jsdom, the same in-memory mock API). |
| `npm run e2e` | Playwright against the running stack (`E2E_BASE_URL`, default http://localhost:5173). |
| `npm run e2e:mock` | Playwright against the mock build (builds `dist-mock`, serves it on port 4174). No backend needed. |
| `npm run lighthouse` | Builds the mock app, serves it, runs Lighthouse (mobile + desktop) on sign in, create account, dashboard, babies, a baby record, new screening, a screening workspace, history, models and settings, and writes `lighthouse/report.json`; fails below performance 90 / accessibility 95 or when a page is not reached. `--no-build` reuses `dist-mock/`. |
| `npm run lint` | ESLint (JavaScript/JSX, react-hooks, jsx-a11y) with zero warnings. |

### Mock mode

`--mode mock` loads `web/.env.mock` (`VITE_MOCK_API=true`). `src/main.jsx` then imports `src/mocks/browser.js`
dynamically (a separate chunk that is not part of normal builds), which points the API client's `fetch` at
`src/mocks/mockApi.js`: plain JavaScript route handlers that implement the INTERFACES §7 endpoints inside the page against an
in-memory, deterministic seed (`src/mocks/db.js`: babies BABY-001…003, four screenings). Sign in with the seed account
`worker@demo.local` / `Demo#2026`.

Mock results imitate the API's stub mode exactly: `modelVersion: "STUB"`, `demoMode: true`, placeholder numbers derived
from a hash of the file (like the ML stub), placeholder overlays labelled "Demo overlay — not a model output", and the
model card `{"trained": false, "message": "not trained yet"}`. The app therefore shows the **"Demo mode — not trained"**
banner and a "Demo result — models not trained" notice on every result. A file whose name contains `blurry` (or
`retake`) fails the mock quality check, which is how the e2e test exercises the retake path.

### Real-stack e2e

```bash
# stack running (python scripts/run.py serve), then:
E2E_IMAGE=/path/to/fundus.jpg npm run e2e        # optional: E2E_BASE_URL, E2E_EMAIL, E2E_PASSWORD
```
Without `E2E_IMAGE` the test is skipped with a message saying how to run it.

Each run creates a baby `E2E-<project>-<time>`. The API has no delete endpoint (by design), so the test cannot remove
it; clean the test leftovers (patients `E2E-*` / `REVIEW-*`, their screenings and stored files) afterwards with:

```bash
npm --prefix api run db:clean-test
```

## Screens

| # | Route | Screen | Primary action |
|---|---|---|---|
| 1 | `/signin` | Sign in (email, password; errors announced); "Continue as guest" (secondary button, shown when the API reports `guestEnabled: true`, and shown disabled while the health check loads); link to "Create an account" | Sign in |
| 1b | `/signup` | Create account (name, email, password ≥ 8 characters, confirm password; each problem shown on its field; an e-mail that already has an account links to sign in). New accounts are health workers and are signed in straight away. Hidden when the API reports `signupEnabled: false` | Create account |
| 2 | `/` | **Dashboard**: four counts from `GET /api/stats` (babies, screening sessions with "N in the last 7 days", photos analysed, sessions referred or not sure), recent sessions table (baby, date and time, photos, model, result, View results), quick actions (Start new screening, Open baby registry, View screening history), results by decision (session counts), recently screened babies. First run (no babies): one empty state with "Register a baby and start a screening". No hard-coded numbers or charts. | Start new screening |
| 3 | `/patients` | **Babies** registry: server search by baby code, table (code, GA, birth weight, screenings, photos, last screening, latest result; secondary columns hide on narrow screens), "Register baby" dialog (code required; GA and birth weight optional) | Register baby / New screening |
| 3b | `/patients/:id` | **Baby record**: details, VSI trend over time (demo results listed but never plotted; a note when real results come from several model versions), screening sessions newest first with per-photo thumbnails and result chips, Open screening / Report | New screening (keeps the baby) |
| 4 | `/screenings/new` (`?patient=<id>` redirects to that baby's workspace) | **New screening**: find a registered baby ("Screen this baby") or register a new one ("Register and start screening"). No visit questionnaire. | Screen this baby |
| 5 | `/patients/:patientId/screen` and `/screenings/:id` | **Screening workspace** (one baby, one session, up to 12 photos): left — baby details, session summary (most urgent result of N photos, visit date, PMA, camera, model), photo list with status (Ready to run / Analysing / Failed / Completed + result chip) and **Add another image**; main — drop zone, pending photo (preview, eye OD / OS / not recorded, Replace image, Remove, **Run screening**, Run all), failed photo (API message + Retry), or the saved result (decision with advice, Key measures: **ROP signs (stage evidence)** first — "Signs of ROP: likely / not detected / unknown" with icon + words and the chance against the review threshold (one decimal for both when they round to the same whole percent), then "Stage N — rough estimate (stage head P%)" (the stage head's own most likely class) or "Stage unclear — specialist to decide" when likely; "No ROP stage suggested" with a tick only for no referral; next to a referral or "not sure" a neutral "Ridge or demarcation line not detected by the model — the specialist still checks the stage"; for unknown "Demo mode: no ROP reading", "No review threshold applies", "Older result: no threshold stored" or "No reading from this model" (wording table in docs/INTERFACES.md §6); "Not read" for a retake — then "Plus disease — vascular severity index (VSI)" gauge 1–9 with zones and "Plus status probabilities" (with a note that "Normal" there does not rule out ROP), overlays original / vessels / ridge / heatmap, **Why this result?**, metadata, disclaimer) with Retake photo for unreadable photos, Add another image, Open patient record, Finish screening. Photos run one at a time (`POST /api/screenings` for the first, `POST /api/screenings/:id/images` after; the URL gains `?session=<id>` without remounting). Optional "Visit details" (PMA, camera, visit date) before the first photo only. Opening a saved session shows stored results; nothing is re-analysed. Below 1100 px the panels stack: result, photo list, baby, session. | Run screening / Add another image / Finish screening |
| 6 | `/history` | **Screening history**: filters (baby code, result, from / to dates; kept in page state, not the URL), table (date and time, baby, photos, result, operator, model), paging 20 per page with "Showing a–b of N" | Open |
| 7 | `/screenings/:id/report` | Report preview (HTML version of the PDF content; per photo a "Signs of ROP (stage evidence)" column with the same text as the PDF — e.g. "Signs of ROP: likely (62%) · Stage 2 — rough estimate (stage head 61%)" — next to the "Plus disease VSI" column) | Download PDF (`GET /api/screenings/:id/report.pdf`) |
| 8 | `/models` (old `/about` redirects) | **Models**: the analysis pipeline in use from `GET /api/health` (model version, mode, components) and the model card from `GET /api/model-card` ("Not trained yet" when untrained; otherwise every section of the card with 95% CIs). No model picker and no claims beyond the card. | — |
| 9 | `/settings` | Theme (system / light / dark), vibration on tap, text size (normal / large / extra large), saved in `localStorage` (`rop.settings.v1`, every access in try/catch) | — |

All screens are route-level chunks (`React.lazy`).

## API integration

- `src/api/constants.js` — decision codes and priority, roles, cameras, the disclaimer text.
- `src/api/normalize.js` — pure converters (unit-tested) that accept every plausible spelling of a backend field
  (camelCase from the API, snake_case passed through from the ML service, decision as string or object, overlays as
  storage URLs or base64 PNGs), e.g. `gradcam` overlay → "heatmap" view, an unknown decision → `NOT_SURE` (the safe
  default), summary decision computed with the INTERFACES priority when the API omits it, envelopes unwrapped.
  `ropSigns` = `{prob, threshold, thresholdState, flag, stageProbs, likelyStage, likelyStageProb, estimatedStage}`:
  `flag` is `prob >= threshold` (`severity.rop_threshold`, the release `t_rop`) when both are present, else
  `severity.rop_flag`; for older results without either it is `true` when a decision reason starts with "Signs of ROP",
  else `null` (shown as "unknown"). `thresholdState` is `stored`, `notApplied` (the key is sent as `null`) or
  `notStored` (no such key: an older result). `likelyStage` / `likelyStageProb` are the stage head's own most likely
  class (0-3, argmax over none / 1 / 2 / 3) and its probability; `estimatedStage` is that class when ROP signs are likely
  and it is a stage, else `null` ("Stage unclear — specialist to decide"). `src/lib/rop.js` turns this into the wording
  (`ropSignsView`, `ropSignsSummary`).
- `src/api/client.js` — `fetch` wrapper (`/api`, `credentials: 'same-origin'` for the `rop_token` cookie, JSON errors
  `{error: {code, message}}` → `ApiError`). `src/api/store.js` + `src/api/hooks.js` — a small cache with loading and
  error states, stale times and `invalidate()` after create/retake (about 150 lines, no library). A 401 anywhere clears
  the session and returns to sign in.
- Every response is scanned for `modelVersion: "STUB"` / `demoMode: true` (`src/lib/demoStore.js`); the health check
  (`GET /api/health`, `mode: "stub"`) also switches the banner on.
- Photos are resized in the browser before upload (`src/lib/resizeImage.js`: longest side 1600 px, JPEG quality 0.92,
  PNG kept lossless, type and name kept; small photos are sent untouched).

## Design tokens

Defined once in `src/theme/tokens.js` and as CSS custom properties in `src/styles/index.css` (a unit test keeps them
in sync); components use them through ordinary CSS classes (`.card`, `.btn-primary`, `.tone-warn`, …). Dark mode applies with
`data-theme="dark"` (Settings) or the OS preference when the theme is "system"; an inline script in `index.html`
applies the saved theme before first paint.

RetinaCare palette (CLAUDE.md B10, changed on 2026-10-29 at the project owner's request): deep medical blue primary,
muted teal secondary, cool off-white background, white panels with subtle borders, restrained status colours.

| Token | Light | Dark | Use |
|---|---|---|---|
| `--bg` | `#F3F5F8` | `#0E141B` | page background |
| `--surface` | `#FFFFFF` | `#151D26` | panels, sidebar, top bar |
| `--text` | `#1B2733` | `#E3E8EE` | body text (dark slate) |
| `--muted` | `#53606F` | `#9EABBA` | secondary text |
| `--primary` | `#1D4F86` | `#86B9EC` | primary actions, links, active navigation, focus |
| `--secondary` | `#2A7472` | `#64BDB6` | muted teal accents (avatar, small highlights) |
| `--ok` | `#2E7D4F` | `#5BC48A` | status: ok (icons, borders, gauge zone) |
| `--warn` | `#B26A00` | `#E9B04F` | status: warn |
| `--danger` | `#B42318` | `#F08A80` | status: danger, error text |
| helpers | `surface-2 #F7F9FB`, `on-primary #FFFFFF`, `primary-soft #E8EFF7`, `secondary-soft #E6F2F1`, `line #DCE2E9`, `line-strong #7A8695`, `ok-soft #EAF5EE`, `warn-soft #FDF4E3`, `danger-soft #FCEDEB`, `focus #1D4F86` | `surface-2 #1B2530`, `on-primary #0B1A2A`, `primary-soft #16283C`, `secondary-soft #12292A`, `line #263241`, `line-strong #6E7D8E`, `ok-soft #13271C`, `warn-soft #2A2213`, `danger-soft #2E1A1A`, `focus #8CC0F0` | tints, borders, focus ring |

All values were chosen for WCAG AA. `src/theme/tokens.test.js` (with the hand-checked maths in
`src/lib/contrast.test.js`) enforces it: every text/background pair used (`TEXT_PAIRS`) must reach 4.5:1 and every
icon/border/focus/gauge pair (`UI_PAIRS`) 3:1. Computed minimums: light text 4.78:1 (secondary on secondary-soft),
light UI 3.20:1; dark text 6.41:1, dark UI 3.55:1. Examples (light): text on bg 13.89, muted on surface-2 6.08, primary
on surface 8.35, white on primary 8.35, danger on surface 6.57, warn icon on white 4.24. Rule that keeps this true: `ok`
and `warn` are never text colours — badge words are always `--text` on the soft tint, the status colour is carried by
icon and border.

Other rules: 8-pt spacing grid (spacing in multiples of 0.5 rem); touch targets 44 px on touch screens and 40 px with a
mouse (checked by an e2e test); modest 8 px panel corners and restrained shadows; page titles 22–24 px; at most one
primary (filled blue) button per area; details behind "Why this result?"; shared page building blocks (page header with
breadcrumbs, panels, data tables, metric tiles, filter toolbar) live in `src/styles/components.css`.

### Status: three colours, always with icon + words

| Decision | Status | Icon | Words |
|---|---|---|---|
| `NO_REFERRAL` | ok | check circle | No referral suggested |
| `REFER_REVIEW` | warn | triangle | Refer for specialist review |
| `NOT_SURE` | warn | question circle | Not sure — please refer |
| `RETAKE` | warn | camera | Retake photo |
| `REFER_URGENT` | danger | octagon | Refer urgently |

VSI gauge zones are definitional (VSI = 1 + 4 × expected rank; anchors 1 / 5 / 9, boundaries at ranks 0.5 and 1.5 →
VSI 3 and 7): normal [1, 3) ok, pre-plus [3, 7) warn, plus [7, 9] danger. Referral decisions always come from the
backend policy, never from these zones.

## Tactile feel and motion

- Motion is deliberately minimal: buttons press in slightly (`.btn:active` scale 0.98) and optionally vibrate
  (`navigator.vibrate(10)`, off by default, Settings → "Vibrate on tap"); the decision badge fades in briefly; overlay
  views crossfade (160 ms); the mobile drawer slides in (180 ms).
- Analysis shows the stepped progress "Checking photo → Reading vessels → Scoring" (announced through `aria-live`), and
  each finished photo is announced ("Photo 2 analysed: Refer urgently").
- `prefers-reduced-motion`: one CSS media query in `src/styles/index.css` turns off every animation, transition and
  press/lift movement.

## Accessibility notes

- Skip link ("Skip to main content"), landmarks (`header`, `nav` "Main", `main#main`, `footer`), one `h1` per page that
  receives focus after each client-side navigation, document titles per page.
- Visible 3 px focus ring on every interactive element; native radios for selections (theme, text size, baby search),
  native `<dialog>` (focus and Escape handled by the browser), button + `aria-expanded` disclosures (content rendered only while open), a checkbox with
  `role="switch"`, and ARIA tabs with arrow-key navigation for the rest.
- Every form control has a label; hints and errors are linked with `aria-describedby`, errors set `aria-invalid`.
- The VSI gauge is `role="meter"` with `aria-valuemin=1`, `aria-valuemax=9`, `aria-valuenow`, `aria-valuetext`
  ("6.2 of 9, pre-plus zone") and visible words; the SVG is decorative. Charts are `aria-hidden` and always paired with
  a data table (probabilities, VSI trend).
- Wide tables scroll inside focusable, labelled regions on phones.
- Text size setting scales the whole UI (everything is in rem).
- Responsive: persistent sidebar from 1024 px, a drawer opened from the top bar below that (Escape and navigation close
  it). The e2e layout test opens every page at 390x844, 768x1024, 1024x768, 1366x768, 1440x900 and 1920x1080, fails on
  any horizontal page scroll and saves full-page screenshots; tables hide secondary columns instead of scrolling.
- Touch targets: 44 px on touch screens, 40 px with a mouse (`(hover: hover) and (pointer: fine)`), checked by e2e.
- `npm run e2e:mock` runs axe (`@axe-core/playwright`, WCAG 2.0/2.1 A + AA + best practices) on every screen (sign in,
  dashboard, new screening, the workspace empty and with a result open, baby record, history, babies, report, models,
  settings in light and dark) at all
  three widths and fails on any serious or critical violation.

## Speed

- Route-level code splitting; the mock layer is a separate chunk that only mock builds load.
- Main bundle (entry + static imports + CSS, gzip -9): **73.3 KB** of the 200 KB budget (`npm run size`, last run on
  this machine, 2026-10-28; 111.1 KB before the stack was simplified).
- Skeleton loaders on every data screen; cached API data (stale times 30 s – 5 min).

### Lighthouse (last run on this machine, 2026-10-28, after the stack was simplified)

`npm run lighthouse` against the mock build (the in-memory mock answers `/api`; all results are STUB and labelled demo), Lighthouse 12,
Playwright's Chromium headless shell (the full Chromium binary could not be started from this sandboxed shell; the script
falls back automatically and uses `CHROME_PATH` when set). Mobile = default config with simulated throttling; desktop =
desktop preset. The run fails below performance 90 or accessibility 95 on any page.

**Reaching the signed-in screens.** Lighthouse opens every page in a fresh tab with cleared storage, so it cannot sign in
through the form first (the mock session lives in `sessionStorage`). In mock builds only, `?mock-session=1` makes the
mock API start signed in as the demo worker (`src/mocks/browser.js`); there is no real backend or account behind it and
the flag does not exist in normal builds (the mock layer is never bundled there). Before auditing, the script opens each
page with Playwright in a fresh context and waits for the loaded screen's document title (loading and error states have
different titles) and checks there was no redirect to `/signin`; it checks Lighthouse's final URL again. Mock ids:
result = screening `s-1`, history = baby `p-1` (`src/mocks/db.js`). All eight pages were reached.

| Page | Mobile perf. | Mobile a11y | Desktop perf. | Desktop a11y | Best practices (m / d) |
|---|---|---|---|---|---|
| `/signin` | 99 | 100 | 100 | 100 | 100 / 100 |
| `/signup` | 99 | 100 | 100 | 100 | 100 / 100 |
| `/` (home) | 99 | 100 | 100 | 100 | 100 / 100 |
| `/screenings/new` | 99 | 100 | 100 | 100 | 100 / 100 |
| `/screenings/s-1` (result) | 99 | 100 | 100 | 100 | 100 / 100 |
| `/babies/p-1` (baby history) | 99 | 100 | 100 | 100 | 100 / 100 |
| `/about` | 99 | 100 | 100 | 100 | 100 / 100 |
| `/settings` | 99 | 100 | 100 | 100 | 100 / 100 |

Targets met on every page (the previous TypeScript/Tailwind build scored 92-95 on mobile). An earlier run of the result page scored 89 (mobile) / 85 (desktop) because of layout shift
(CLS 0.12 / 0.29): the window's scrollbar appeared when the result replaced its loading skeleton (the centred layout
jumped sideways) and the footer was pushed down. Fixed with `scrollbar-gutter: stable` on `html` and a full-height
`PageSkeleton`. In the mock data every visit is a demo (STUB) result, so the baby-history page shows no trend chart
(demo points are never plotted). Full reports:
`web/lighthouse/lhr-<mobile|desktop>-<page>.json` (gitignored); summary `web/lighthouse/report.json`.
`--only=result,about` audits a subset.

## Tests

- Unit (Vitest, `npm test`): contrast maths with hand-checked values and AA checks for all token pairs; CSS ↔ token sync;
  VSI zones and gauge geometry; `<VsiGauge>` (meter role, aria values, zone words); `<DecisionBadge>` (icon + words +
  status for every code); resize util (hand-computed target sizes, JPEG 0.92, PNG lossless, fallback); settings
  persistence (round trip, broken JSON, throwing storage); validation; formatting (missing values never invented);
  model-card rendering helpers (CI formats); API normalisers and client (multipart fields, error mapping); mock fixtures
  (VSI = 1 + 4(p1 + 2 p2), valid PDF); route rendering with the in-memory mock API (sign in and the shell, workspace with saved
  results, legacy redirects, new screening, report, models untrained/trained, settings, 404) plus one test file per screen
  (Dashboard, Patients, PatientRecord, StartScreening, Workspace, History, Models, Report, Settings, SignUp).
- e2e (`npm run e2e:mock`): sign in → dashboard → new screening (register baby) → workspace: photo 1 run → photo 2
  (blurry) run → Retake photo → photo 3 run → earlier results still attached to their photos → Finish → baby record →
  saved session → report → PDF download, at 360 / 768 / 1280 px with axe on every screen; plus file-type refusal and
  removing a queued photo, keyboard use of the workspace, touch targets, sign-up, history filters and registry search,
  and the six-viewport layout test.

## File map

```
web/
  index.html                 theme-before-paint script, root
  vite.config.js             ports, /api proxy (off in mock mode), manifest, Vitest config
  playwright.config.js       e2e (real stack)      playwright.mock.config.js   e2e:mock
  scripts/check-size.mjs     bundle budget          scripts/lighthouse.mjs      Lighthouse runner
  e2e/support/               flow steps, axe helper, synthetic PNG generator
  public/fonts/              self-hosted Inter (woff2) + licence
  src/api/                   constants.js, normalize.js, client.js, store.js (cache), hooks.js
  src/app/                   AppShell (sidebar, top bar, drawer), RequireAuth, settings context, route focus
  src/components/            Brand, Button, DecisionBadge, VsiGauge, OverlayViewer, ResultDetails, AnalysisProgress,
                             RegisterBabyForm / Dialog, ScreeningList, Icons, ui (PageHeader, Panel, states), charts/
  src/components/workspace/  image queue, drop zone, pending / saved photo views, visit details, file checks
  src/screens/               SignIn, SignUp, Dashboard, Patients, PatientRecord, StartScreening, Workspace, History, Report,
                             Models, Settings, NotFound
  src/lib/                   contrast, vsi, gauge, trend, resizeImage, settings, validation, format, modelCard, demoStore,
                             nav (sidebar items, section of a path)
  src/mocks/                 in-memory mock API, db, STUB fixtures (dev:mock, tests, e2e:mock)
  src/styles/                index.css (tokens, base), shell.css (sidebar, top bar), components.css (page header, panels,
                             tables, metric tiles), page styles: workspace, patients, dashboard, history, result, forms
  src/theme/tokens.js        design tokens + AA pair lists
```

## Contract notes for integration

- The first upload of a session sends a `date` form field (yyyy-mm-dd) only when the visit date is not today; the API
  stores such a date at 12:00 UTC, and the app then shows the date without a time (`isDateOnly` in src/lib/format.js).
  For a visit today the server stamps the real time.
- Overlays are read from `evidence.overlays.{vessels,ridge,gradcam}` as URLs (`/api/images/:id/overlays/:kind`, as the API
  serializer produces) or base64 PNGs (`*_png`); a missing overlay disables its toggle with "not available".
- The health endpoint is read defensively (`mode`, `modelVersion`, `ml.mode`, `ml.model_version`, `demoMode`).

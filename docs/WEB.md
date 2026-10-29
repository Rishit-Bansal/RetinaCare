# Web app (Module 4, CLAUDE.md B10)

React 18 + Vite 6 with plain JavaScript (`.jsx` / `.js`) and plain CSS, plus React Router 6. That is the whole runtime:
no UI kit, no CSS framework, no data-fetching or animation library. Dialogs, tabs, switches and disclosures are native
HTML elements with the right ARIA; motion is CSS transitions and keyframes; the VSI gauge, trend chart and icons are
hand-written SVG; uploads use the browser's own drag-and-drop and `<input type="file">`. Inter is self-hosted
(`public/fonts/*.woff2` with an `@font-face` rule, no Google Fonts requests). Everything lives in `web/`.

**Screening support only. Not a diagnosis.** The disclaimer is in the app-shell footer on every screen and in the
body of the result, quality, report, sign-in and About screens.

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
| `npm run lighthouse` | Builds the mock app, serves it, runs Lighthouse (mobile + desktop) on sign in, create account, home, new screening, a result, a baby history, about and settings, and writes `lighthouse/report.json`; fails below performance 90 / accessibility 95 or when a page is not reached. `--no-build` reuses `dist-mock/`. |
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
| 1 | `/signin` | Sign in (email, password; errors announced); link to "Create an account" | Sign in |
| 1b | `/signup` | Create account (name, email, password ≥ 8 characters, confirm password; each problem shown on its field; an e-mail that already has an account links to sign in). New accounts are health workers and are signed in straight away. Hidden when the API reports `signupEnabled: false` | Create account |
| 2 | `/` | Home: greeting, recent screenings with decision badges ("Demo — not trained" tag next to the badge for STUB results) | New screening |
| 3 | `/screenings/new` (`?patient=<id>` preselects) | Wizard: baby (search or add: code, optional GA weeks and BW grams) → visit (optional PMA weeks, optional camera defaulting to "Not known", date) → photos (drag-and-drop area or file picker, 1–4 JPEG/PNG, eye OD/OS per photo, previews). Stepped progress while analysing. | Continue / Analyse photos |
| 4 | `/screenings/:id/quality` | Quality feedback: each RETAKE photo with its reasons and a one-tap **Retake photo** (`<input type="file" capture="environment">` → `POST /api/screenings/:id/images/:imageId/retake`) | Retake photo / See result |
| 5 | `/screenings/:id` | Result: overall decision (appears last), per-photo tabs; per photo: decision badge, VSI gauge 1–9 (normal / pre-plus / plus zones, `role="meter"`), overlay toggles (original / vessels / ridge in magenta with a white outline or a "No ridge found" banner / heatmap limited to the retina, smoothed, strongest areas only; crossfade), **Why this result?** (decision reasons, vessel measurements table, class probabilities chart + table, confidence, calibrated flag, signs of ROP: ROP-signs probability and most likely stage, quality / unusual-image / bleeding checks, model version) | View report |
| 6 | `/babies/:id` | Baby history: VSI trend line over PMA (or date) with zone bands + data table, list of screenings. Demo (STUB) visits are tagged "Demo — not trained" in the table and the list and are never plotted | New screening for this baby |
| 7 | `/screenings/:id/report` | Report preview (HTML version of the PDF content) | Download PDF (`GET /api/screenings/:id/report.pdf`) |
| 8 | `/about` | About the model: rendered **only** from `GET /api/model-card`; "Not trained yet" when untrained; otherwise every section of the card (intended use, datasets, metric tables with 95% CIs when present, limitations, G1–G5 / O1–O6 mapping if included). No number is hard-coded. | — |
| 9 | `/settings` | Theme (system / light / dark), vibration on tap, text size (normal / large / extra large), saved in `localStorage` (`rop.settings.v1`, every access in try/catch) | — |

All screens are route-level chunks (`React.lazy`).

## API integration

- `src/api/constants.js` — decision codes and priority, roles, cameras, the disclaimer text.
- `src/api/normalize.js` — pure converters (unit-tested) that accept every plausible spelling of a backend field
  (camelCase from the API, snake_case passed through from the ML service, decision as string or object, overlays as
  storage URLs or base64 PNGs), e.g. `gradcam` overlay → "heatmap" view, an unknown decision → `NOT_SURE` (the safe
  default), summary decision computed with the INTERFACES priority when the API omits it, envelopes unwrapped.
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

| Token | Light | Dark | Use |
|---|---|---|---|
| `--bg` | `#F7F5F2` | `#121417` | page background |
| `--surface` | `#FFFFFF` | `#1B1F24` | cards |
| `--text` | `#1F2933` | `#E6E8EB` | body text |
| `--muted` | `#5B6670` | `#A3ADB8` | secondary text |
| `--primary` | `#0F766E` | `#2DD4BF` | primary actions, links, focus |
| `--ok` | `#2F855A` | `#5CC98A` | status: ok (icons, borders, gauge zone) |
| `--warn` | `#B7791F` | `#F0B44C` | status: warn |
| `--danger` | `#C53030` | `#F28B82` | status: danger, error text |
| helpers | `surface-2 #F1EEE9`, `on-primary #FFFFFF`, `primary-soft #E3F1EF`, `line #E4DFD8`, `line-strong #808A93`, `ok-soft #E9F4EE`, `warn-soft #FBF2E3`, `danger-soft #FCEBEB`, `focus #0F766E` | `surface-2 #242A31`, `on-primary #0B1F1C`, `primary-soft #12302C`, `line #2E353D`, `line-strong #717D89`, `ok-soft #15291E`, `warn-soft #2B2313`, `danger-soft #311B1B`, `focus #5EEAD4` | tints, borders, focus ring |

Light values of the eight B10 tokens and the four given dark tokens are exactly as specified; the dark `muted / ok / warn /
danger` and all helper tokens were chosen for WCAG AA. `src/theme/tokens.test.js` (with the hand-checked maths in
`src/lib/contrast.test.js`) enforces it: every text/background pair used (`TEXT_PAIRS`) must reach
4.5:1 and every icon/border/focus/gauge pair (`UI_PAIRS`) 3:1. Computed minimums: light text 4.72:1, light UI 3.03:1;
dark text 6.21:1, dark UI 3.37:1. Examples (light): text on bg 13.56, muted on surface-2 5.07, primary on surface 5.47,
white on primary 5.47, danger on surface 5.47, warn icon on white 3.64. Rule that keeps this true: `ok` and `warn` are
never text colours — badge words are always `--text` on the soft tint, the status colour is carried by icon and border.

Other rules: 8-pt spacing grid (spacing in multiples of 0.5 rem), touch targets at least 44 px (`min-height: 2.75rem`; checked by
an e2e test), rounded 16 px cards, one primary (filled teal) button per screen, details behind "Why this result?".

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

- Buttons press in (`.btn:active` scale 0.97, 120 ms spring-like easing) and optionally vibrate (`navigator.vibrate(10)`, off by
  default, Settings → "Vibrate on tap").
- The upload tile lifts on drag-over; analysis shows the stepped progress "Checking photo → Reading vessels → Scoring"
  (announced through `aria-live`); per-photo results slide up and decision badges appear last; overlay views crossfade.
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
- Responsive at 360 / 768 / 1280 px: bottom navigation on phones, header navigation from 768 px; e2e checks that no page
  scrolls horizontally at any of the three widths.
- `npm run e2e:mock` runs axe (`@axe-core/playwright`, WCAG 2.0/2.1 A + AA + best practices) on every screen (sign in,
  home, all wizard steps, quality, result with details open, history, report, about, settings in light and dark) at all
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
  (VSI = 1 + 4(p1 + 2 p2), valid PDF); route rendering with the in-memory mock API (sign in, home, result, quality, wizard,
  history, report, about untrained/trained, settings, 404).
- e2e (`npm run e2e:mock`): full flow sign in → new screening (new baby, visit, two photos) → quality / retake → result
  (VSI meter, overlays, "Why this result?") → history → report → PDF download, at 360 / 768 / 1280 px with axe on every
  screen; plus no-horizontal-scroll and 44 px touch-target checks.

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
  src/app/                   AppShell, RequireAuth, settings context, route focus
  src/components/            Button, DecisionBadge, VsiGauge, OverlayViewer, ResultDetails, AnalysisProgress, Icons, charts/
  src/screens/               SignIn, Home, NewScreening, QualityFeedback, Result, BabyHistory, Report, About, Settings
  src/lib/                   contrast, vsi, gauge, trend, resizeImage, settings, validation, format, modelCard, demoStore
  src/mocks/                 in-memory mock API, db, STUB fixtures (dev:mock, tests, e2e:mock)
  src/styles/                index.css (tokens, base, motion), shell.css, forms.css, result.css
  src/theme/tokens.js        design tokens + AA pair lists
```

## Contract notes for integration

- The screening upload also sends a `date` form field (yyyy-mm-dd, the visit date chosen in the wizard). It is not pinned
  in INTERFACES §7; the API may ignore it (then the server date is used).
- Overlays are read from `evidence.overlays.{vessels,ridge,gradcam}` as URLs (`/api/images/:id/overlays/:kind`, as the API
  serializer produces) or base64 PNGs (`*_png`); a missing overlay disables its toggle with "not available".
- The health endpoint is read defensively (`mode`, `modelVersion`, `ml.mode`, `ml.model_version`, `demoMode`).

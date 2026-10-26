"""Build the image-quality marking sheet (CLAUDE.md B5.6 "Thresholds tuned on 100 hand-marked images").

Samples ``N`` (default 100) infant images from the manifest, stratified by dataset / camera (seed 42), computes their
quality scores and writes, into ``data/interim/quality_marking/``:

- ``sample_100.csv``     ``image_id, path, dataset, camera, blur, brightness, glare, fov_fraction, fov_found, tile``
                         (the file name follows ``N``). An existing sample file is **reused** (so marks already made
                         against its tile numbers stay valid) unless ``--resample`` is given.
- ``sheet.html``         a self-contained page: numbered thumbnails with radio buttons
                         good / blurry / dark / bright / glare / no_fundus, a marker name and an "Export CSV" button
                         that downloads ``quality_marks.csv`` (``image_id, label, marker, tile, dataset, camera, note``)
                         for ``scripts/tune_quality.py``. Progress is kept in the browser while marking.
- ``contact_01.png`` ... 5 x 4 grids of numbered tiles (tile number = ``tile`` column) for marking from images.

Usage::

    python scripts/quality_marking_sheet.py [--manifest PARQUET] [--n 100] [--seed 42] [--out-dir DIR] [--resample]
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ropnet.config import DISCLAIMER, INTERIM, MANIFEST_PATH  # noqa: E402
from ropnet.preprocess.pipeline import load_image  # noqa: E402
from ropnet.safety import load_safety_config  # noqa: E402
from ropnet.safety.quality import DEFAULT_SCORE_PARAMS, QUALITY_LABELS, quality_scores  # noqa: E402

DEFAULT_OUT = INTERIM / "quality_marking"


def log(msg: str) -> None:
    print(f"[quality_marking_sheet] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------- sampling
def allocate(sizes: dict[Any, int], n: int) -> dict[Any, int]:
    """Spread ``n`` draws over strata as evenly as possible (each stratum capped by its size).

    Every stratum first gets an equal share; capacity left unused by small strata is handed to the larger ones
    (largest remaining capacity first). Hand check: sizes {a: 2, b: 50, c: 50}, n = 10 -> round 1: share
    10 // 3 = 3, b 3, c 3, a capped at 2 (8 given, 2 left); round 2 over {b, c}: share 2 // 2 = 1 -> b 4, c 4.
    Result {a: 2, b: 4, c: 4} (total 10).
    """
    total = sum(sizes.values())
    n = min(n, total)
    alloc = {k: 0 for k in sizes}
    remaining = n
    open_keys = [k for k in sizes if sizes[k] > 0]
    while remaining > 0 and open_keys:
        share = max(1, remaining // len(open_keys))
        for k in sorted(open_keys, key=lambda k: (-(sizes[k] - alloc[k]), str(k))):
            if remaining == 0:
                break
            give = min(share, sizes[k] - alloc[k], remaining)
            alloc[k] += give
            remaining -= give
        open_keys = [k for k in open_keys if alloc[k] < sizes[k]]
    return alloc


def stratified_sample(man: pd.DataFrame, n: int, seed: int, domain: str | None = "baby") -> pd.DataFrame:
    """``n`` rows stratified by ``(dataset, camera)``; deterministic for a given seed."""
    df = man if domain is None else man[man["domain"] == domain]
    if df.empty:
        raise ValueError(f"no manifest rows with domain={domain!r}")
    groups = {k: g for k, g in df.groupby(["dataset", "camera"], sort=True)}
    alloc = allocate({k: len(g) for k, g in groups.items()}, n)
    parts = [g.sample(n=alloc[k], random_state=seed) for k, g in groups.items() if alloc[k] > 0]
    out = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


# ----------------------------------------------------------------------------------------------- images
def _abs(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def thumbnail(rgb: np.ndarray, side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = side / max(h, w)
    th = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((side, side, 3), np.uint8)
    y0, x0 = (side - th.shape[0]) // 2, (side - th.shape[1]) // 2
    canvas[y0:y0 + th.shape[0], x0:x0 + th.shape[1]] = th
    return canvas


def jpeg_b64(rgb: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:  # pragma: no cover
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def contact_sheets(thumbs: list[tuple[int, np.ndarray]], out_dir: Path, cols: int = 5, rows: int = 4,
                   side: int = 300) -> list[Path]:
    """Write ``contact_XX.png`` grids of ``cols x rows`` numbered tiles; returns the paths."""
    per = cols * rows
    pad, label_h = 6, 34
    paths: list[Path] = []
    for s in range(0, len(thumbs), per):
        chunk = thumbs[s:s + per]
        sheet = np.full((rows * (side + label_h + pad) + pad, cols * (side + pad) + pad, 3), 245, np.uint8)
        for j, (tile, im) in enumerate(chunk):
            r, c = divmod(j, cols)
            y = pad + r * (side + label_h + pad)
            x = pad + c * (side + pad)
            sheet[y + label_h:y + label_h + side, x:x + side] = im
            cv2.putText(sheet, f"#{tile}", (x + 4, y + label_h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2,
                        cv2.LINE_AA)
        p = out_dir / f"contact_{s // per + 1:02d}.png"
        ok, buf = cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        if not ok:  # pragma: no cover
            raise RuntimeError("PNG encoding failed")
        buf.tofile(str(p))
        paths.append(p)
    return paths


# ----------------------------------------------------------------------------------------------- html
_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quality Marking Sheet</title>
<style>
:root {{ --bg:#F7F5F2; --surface:#FFFFFF; --text:#1F2933; --muted:#5B6670; --primary:#0F766E; --border:#d9d4cc; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#121417; --surface:#1B1F24; --text:#E6E8EB; --muted:#9aa4ae;
  --primary:#2DD4BF; --border:#2c333b; }} }}
* {{ box-sizing: border-box; }}
body {{ margin:0; padding:16px; background:var(--bg); color:var(--text); font:15px/1.45 system-ui, sans-serif; }}
header {{ position:sticky; top:0; background:var(--bg); padding:8px 0 12px; z-index:2;
  border-bottom:1px solid var(--border); }}
h1 {{ font-size:20px; margin:0 0 6px; }}
.note {{ color:var(--muted); margin:4px 0; }}
.bar {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:8px; }}
input[type=text] {{ padding:8px 10px; min-height:44px; border:1px solid var(--border); border-radius:8px;
  background:var(--surface); color:var(--text); }}
button {{ min-height:44px; padding:0 16px; border:0; border-radius:8px; background:var(--primary); color:#fff;
  font-weight:600; cursor:pointer; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(260px, 1fr)); gap:12px; margin-top:16px; }}
.card {{ background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:10px; }}
.card.done {{ outline:2px solid var(--primary); }}
.card img {{ width:100%; height:auto; border-radius:6px; display:block; background:#000; }}
.meta {{ font-size:12px; color:var(--muted); word-break:break-all; margin:6px 0; }}
.opts {{ display:flex; flex-wrap:wrap; gap:4px 10px; }}
.opts label {{ display:inline-flex; align-items:center; gap:4px; min-height:32px; cursor:pointer; }}
</style></head><body>
<header>
  <h1>Image-quality marking ({n} photos)</h1>
  <p class="note">For each photo choose the main problem, or <b>good</b> if the posterior-pole vessels are gradable.
  The tile numbers match the contact sheets (contact_XX.png). Scores are shown for reference only.</p>
  <p class="note">{disclaimer}</p>
  <div class="bar">
    <input type="text" id="marker" placeholder="Your name / initials" aria-label="Marker name">
    <button type="button" id="export">Export CSV</button>
    <span id="progress" class="note"></span>
  </div>
</header>
<main class="grid" id="grid">{cards}</main>
<script>
const LABELS = {labels};
const ITEMS = {items};
const KEY = "quality-marks-v1";
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ state = {{}}; }}
function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(state)); }} catch (e) {{}} }}
function refresh() {{
  let done = 0;
  for (const it of ITEMS) {{
    const card = document.getElementById("card-" + it.tile);
    const lab = (state.marks || {{}})[it.image_id];
    card.classList.toggle("done", !!lab);
    if (lab) {{ done++; const r = card.querySelector('input[value="' + lab + '"]'); if (r) r.checked = true; }}
  }}
  document.getElementById("progress").textContent = done + " / " + ITEMS.length + " marked";
}}
document.getElementById("marker").value = state.marker || "";
document.getElementById("marker").addEventListener("input", e => {{ state.marker = e.target.value; save(); }});
document.getElementById("grid").addEventListener("change", e => {{
  if (e.target.type !== "radio") return;
  state.marks = state.marks || {{}};
  state.marks[e.target.dataset.id] = e.target.value; save(); refresh();
}});
function csvCell(v) {{ v = String(v == null ? "" : v); return /[",\\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }}
document.getElementById("export").addEventListener("click", () => {{
  const marker = (state.marker || "").trim() || "unknown";
  const rows = [["image_id", "label", "marker", "tile", "dataset", "camera", "note"]];
  for (const it of ITEMS) {{
    const lab = (state.marks || {{}})[it.image_id];
    if (lab) rows.push([it.image_id, lab, marker, it.tile, it.dataset, it.camera, "marked with sheet.html"]);
  }}
  const blob = new Blob([rows.map(r => r.map(csvCell).join(",")).join("\\n") + "\\n"], {{type: "text/csv"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "quality_marks.csv"; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}});
refresh();
</script></body></html>
"""


def build_html(items: list[dict[str, Any]], thumbs_b64: dict[int, str]) -> str:
    cards = []
    for it in items:
        t = int(it["tile"])
        opts = "".join(
            f'<label><input type="radio" name="m{t}" value="{lab}" data-id="{html.escape(str(it["image_id"]))}">'
            f"{lab.replace('_', ' ')}</label>" for lab in QUALITY_LABELS)
        scores = (f"blur {it['blur']:.1f} · brightness {it['brightness']:.0f} · glare {it['glare']:.3f} · "
                  f"FOV {it['fov_fraction']:.2f}") if np.isfinite(it.get("blur", np.nan)) else "unreadable image"
        cards.append(
            f'<section class="card" id="card-{t}"><b>#{t}</b>'
            f'<img loading="lazy" alt="photo {t}" src="data:image/jpeg;base64,{thumbs_b64.get(t, "")}">'
            f'<div class="meta">{html.escape(str(it["image_id"]))}<br>{html.escape(str(it["dataset"]))} / '
            f'{html.escape(str(it["camera"]))}<br>{scores}</div><div class="opts">{opts}</div></section>')
    js_items = [{"image_id": str(it["image_id"]), "tile": int(it["tile"]), "dataset": str(it["dataset"]),
                 "camera": str(it["camera"])} for it in items]
    return _PAGE.format(n=len(items), disclaimer=html.escape(DISCLAIMER), cards="\n".join(cards),
                        labels=json.dumps(list(QUALITY_LABELS)), items=json.dumps(js_items))


# ----------------------------------------------------------------------------------------------- main
def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    cfg = (load_safety_config().get("quality") or {})
    mcfg = cfg.get("marking_sheet") or {}
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--n", type=int, default=int(mcfg.get("n", 100)))
    ap.add_argument("--seed", type=int, default=int(mcfg.get("seed", 42)))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--thumb", type=int, default=int(mcfg.get("thumb_px", 300)))
    ap.add_argument("--domain", default=str(mcfg.get("domain", "baby")))
    ap.add_argument("--resample", action="store_true", help="draw a new sample even if the sample CSV exists")
    args = ap.parse_args(argv)
    cols, rows = (list(mcfg.get("grid", [5, 4])) + [5, 4])[:2]
    params = {**DEFAULT_SCORE_PARAMS, **(cfg.get("scoring") or {})}

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_csv = out_dir / f"sample_{args.n}.csv"
    if sample_csv.exists() and not args.resample:
        sample = pd.read_csv(sample_csv, dtype={"image_id": str, "path": str})
        log(f"reusing {sample_csv} ({len(sample)} images; pass --resample to draw a new one)")
        if "tile" not in sample.columns:
            sample["tile"] = np.arange(1, len(sample) + 1)
    else:
        man = pd.read_parquet(args.manifest)
        sample = stratified_sample(man, args.n, args.seed, args.domain or None)
        sample = sample[["image_id", "path", "dataset", "camera"]].copy()
        sample["tile"] = np.arange(1, len(sample) + 1)
        log(f"sampled {len(sample)} images: {sample.groupby(['dataset', 'camera']).size().to_dict()}")

    items: list[dict[str, Any]] = []
    thumbs: list[tuple[int, np.ndarray]] = []
    thumbs_b64: dict[int, str] = {}
    for r in sample.to_dict("records"):
        t = int(r["tile"])
        item = {"image_id": r["image_id"], "path": r["path"], "dataset": r.get("dataset", ""),
                "camera": r.get("camera", ""), "tile": t, "blur": np.nan, "brightness": np.nan, "glare": np.nan,
                "fov_fraction": np.nan, "fov_found": False}
        try:
            rgb = load_image(_abs(str(r["path"])))
        except (FileNotFoundError, ValueError, OSError) as exc:
            log(f"WARNING: cannot read {r['image_id']}: {exc}")
            rgb = None
        if rgb is not None:
            s = quality_scores(rgb, params=params)
            item.update({k: s[k] for k in ("blur", "brightness", "glare", "fov_fraction", "fov_found")})
            th = thumbnail(rgb, args.thumb)
        else:
            th = np.zeros((args.thumb, args.thumb, 3), np.uint8)
        thumbs.append((t, th))
        thumbs_b64[t] = jpeg_b64(th)
        items.append(item)

    table = pd.DataFrame(items)[["image_id", "path", "dataset", "camera", "blur", "brightness", "glare",
                                 "fov_fraction", "fov_found", "tile"]]
    if not (sample_csv.exists() and not args.resample):
        table.to_csv(sample_csv, index=False)
    (out_dir / "scores.csv").write_text(table.to_csv(index=False), encoding="utf-8")
    sheet = out_dir / "sheet.html"
    sheet.write_text(build_html(items, thumbs_b64), encoding="utf-8")
    pngs = contact_sheets(thumbs, out_dir, int(cols), int(rows), args.thumb)
    log(f"wrote {sheet}, {len(pngs)} contact sheet(s) and {sample_csv.name}")
    return {"sample_csv": sample_csv, "sheet": sheet, "contact_sheets": pngs, "n": len(items)}


if __name__ == "__main__":
    main()

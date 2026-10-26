"""Inspect every downloaded dataset, run its adapter, and write data/DATASETS_FOUND.md (CLAUDE.md B0.4, M1.1).

For each dataset in configs/datasets.yaml this script records what was actually found on disk
(file counts per folder, extensions, sampled resolutions), runs the adapter in
ml/ropnet/data/adapters/<key>.py, stores the adapter output in data/interim/adapters/<key>.parquet
and copies the adapter's FINDINGS into the report. Missing datasets are logged, not fatal (B0.5).

Usage:  python scripts/inspect_datasets.py [keys...]
"""
from __future__ import annotations

import argparse
import collections
import importlib
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from ropnet.config import INTERIM, RAW, load_config  # noqa: E402

ADAPTER_FOR = {"farfum": "farfum", "czech": "czech", "hvdropdb": "hvdropdb", "szeh": "szeh", "macretina": "macretina",
               "drive": "adult", "stare": "adult", "chase": "adult", "hrf": "adult", "fives": "adult",
               "aptos": "adult"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".ppm", ".gif", ".gz"}


def raw_dir(key: str, spec: dict) -> Path:
    return RAW / "adult" / key if spec.get("domain") == "adult" else RAW / key


def survey(folder: Path, max_dirs: int = 25, sample_per_dir: int = 3) -> list[str]:
    """Folder -> image count, extensions and a few sampled resolutions (only image-holding folders)."""
    lines = []
    by_dir: dict[Path, list[Path]] = collections.defaultdict(list)
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXT and "archives" not in p.parts:
            by_dir[p.parent].append(p)
    for d in sorted(by_dir)[:max_dirs]:
        files = by_dir[d]
        exts = collections.Counter(f.suffix.lower() for f in files)
        sizes = collections.Counter()
        for f in files[:sample_per_dir]:
            try:
                with Image.open(f) as im:
                    sizes[f"{im.size[0]}x{im.size[1]} {im.mode}"] += 1
            except Exception:  # noqa: BLE001
                sizes["unreadable/compressed"] += 1
        lines.append(f"`{d.relative_to(folder).as_posix() or '.'}`: {len(files)} files "
                     f"({', '.join(f'{k} {v}' for k, v in exts.items())}); sampled: "
                     f"{', '.join(sizes)}")
    if len(by_dir) > max_dirs:
        lines.append(f"... {len(by_dir) - max_dirs} more image folders")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*")
    args = ap.parse_args()
    cfg = load_config(ROOT / "configs" / "datasets.yaml")
    summary_path = RAW / "_download_summary.json"
    dl = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    out_dir = INTERIM / "adapters"
    out_dir.mkdir(parents=True, exist_ok=True)
    findings_path = INTERIM / "adapter_findings.json"
    findings = json.loads(findings_path.read_text()) if findings_path.exists() else {}
    keys = args.keys or list(cfg["datasets"])
    for key in keys:
        spec = cfg["datasets"][key]
        folder = raw_dir(key, spec)
        entry = {"key": key, "status": spec.get("status"), "domain": spec.get("domain"),
                 "licence": spec.get("licence", ""), "paper": spec.get("paper", ""), "note": spec.get("note", ""),
                 "download": dl.get(key, {}), "found": folder.exists(), "survey": [], "findings": [],
                 "rows": 0, "error": None, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        print(f"[{key}] inspecting {folder}")
        if folder.exists():
            entry["survey"] = survey(folder)
        adapter = ADAPTER_FOR.get(key)
        if folder.exists() and adapter and entry["survey"]:
            try:
                mod = importlib.import_module(f"ropnet.data.adapters.{adapter}")
                df = mod.build(folder) if adapter != "adult" else mod.build(folder, key)
                df.to_parquet(out_dir / f"{key}.parquet", index=False)
                entry["rows"] = int(len(df))
                entry["findings"] = list(getattr(mod, "FINDINGS", []))
                print(f"[{key}] adapter -> {len(df)} rows")
            except Exception as exc:  # noqa: BLE001 - log and continue (B0.5)
                entry["error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
        else:
            stale = out_dir / f"{key}.parquet"
            if stale.exists():
                stale.unlink()
            entry["error"] = entry["error"] or ("not downloaded / no images found" if adapter else
                                                "no adapter (optional dataset)")
        findings[key] = entry
        findings_path.write_text(json.dumps(findings, indent=1, default=str))
    write_report(cfg, findings)


def write_report(cfg: dict, findings: dict) -> None:
    lines = ["# Datasets found", "",
             "Generated by `scripts/inspect_datasets.py` from what is actually on disk. Formats were inspected, "
             "not assumed (CLAUDE.md B0.4). Missing datasets are logged and skipped (B0.5). Images are never "
             "committed to git; the Czech set is non-commercial.", "",
             "| Key | Status | Domain | Downloaded | Manifest rows | Problem |", "|---|---|---|---|---|---|"]
    for key in cfg["datasets"]:
        e = findings.get(key)
        if not e:
            lines.append(f"| {key} | {cfg['datasets'][key].get('status')} | {cfg['datasets'][key].get('domain')} "
                         "| not inspected | 0 | — |")
            continue
        ok = "yes" if e["found"] and e["survey"] else "no"
        lines.append(f"| {key} | {e['status']} | {e['domain']} | {ok} | {e['rows']} | {e['error'] or '—'} |")
    for key in cfg["datasets"]:
        e = findings.get(key)
        if not e:
            continue
        lines += ["", f"## {key}", ""]
        if e.get("paper"):
            lines.append(f"- Source paper: {e['paper']}")
        if e.get("licence"):
            lines.append(f"- Licence / terms: {e['licence']}")
        if e.get("note"):
            lines.append(f"- Note: {e['note']}")
        d = e.get("download") or {}
        if d:
            lines.append(f"- Download: {'OK' if d.get('ok') else 'FAILED'} ({d.get('time', '')})"
                         + (f" — {d['error']}" if d.get("error") else ""))
        if e["survey"]:
            lines.append("- Raw layout (image folders):")
            lines += [f"  - {s}" for s in e["survey"]]
        if e["findings"]:
            lines.append("- Adapter findings:")
            lines += [f"  - {f}" for f in e["findings"]]
        if e["error"]:
            lines.append(f"- Status: {e['error']}")
    out = ROOT / "data" / "DATASETS_FOUND.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

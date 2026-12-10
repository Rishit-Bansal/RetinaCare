"""Download every dataset listed in configs/datasets.yaml into data/raw/<key>/.

Rules (CLAUDE.md B0.4/B0.5): formats are never assumed here - this script only fetches
and extracts. A dataset that cannot be fetched is skipped and logged; the run continues.
Status for each dataset is written to data/raw/<key>/_download.json and summarised in
data/raw/_download_summary.json (read by inspect_datasets.py and check_human_steps.py).

Usage:
    python scripts/download_data.py                # all datasets
    python scripts/download_data.py farfum szeh    # selected keys
    python scripts/download_data.py --no-extract
    python scripts/download_data.py --force czech  # download again although already extracted

Datasets downloaded and extracted by an earlier run are skipped, so the archives under data/raw/*/archives can be
deleted after extraction to save space (label spreadsheets kept there are still read by the adapters).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "rop-screening-research-downloader/1.0"}
SEVEN_ZIP_CANDIDATES = [
    shutil.which("7z"),
    r"C:\Program Files\7-Zip\7z.exe",
    r"C:\Program Files (x86)\7-Zip\7z.exe",
    "/usr/bin/7z",
]


def load_yaml(path: Path) -> dict:
    try:
        import yaml  # type: ignore
    except ImportError:  # pragma: no cover - setup installs pyyaml
        sys.exit("pyyaml is required: run `make setup` first")
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def http_json(url: str, body: dict | None = None) -> object:
    data = json.dumps(body).encode() if body is not None else None
    headers = dict(UA)
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def fetch(url: str, dest: Path, expected_size: int | None = None, retries: int = 4) -> Path:
    """Stream a URL to disk with resume support. Skips files already complete."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size and dest.stat().st_size == expected_size:
        print(f"  = {dest.name} already complete")
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            start = part.stat().st_size if part.exists() else 0
            headers = dict(UA)
            if start:
                headers["Range"] = f"bytes={start}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                mode = "ab" if start and resp.status == 206 else "wb"
                if mode == "wb":
                    start = 0
                total = resp.headers.get("Content-Length")
                total = int(total) + start if total else expected_size
                done, t0, last = start, time.time(), 0.0
                with open(part, mode) as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 15:
                            last = time.time()
                            pct = f"{100 * done / total:5.1f}%" if total else ""
                            rate = (done - start) / max(1e-6, time.time() - t0) / 1e6
                            print(f"    {dest.name}: {done / 1e6:8.1f} MB {pct} {rate:5.1f} MB/s", flush=True)
            if expected_size and part.stat().st_size != expected_size:
                raise IOError(f"size mismatch {part.stat().st_size} != {expected_size}")
            part.replace(dest)
            print(f"  + {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            return dest
        except (urllib.error.URLError, IOError, TimeoutError) as exc:
            print(f"  ! attempt {attempt} failed for {url}: {exc}")
            time.sleep(5 * attempt)
    raise RuntimeError(f"failed to download {url}")


def seven_zip() -> str | None:
    for cand in SEVEN_ZIP_CANDIDATES:
        if cand and Path(cand).exists():
            return cand
    return None


def extract(archive: Path, out_dir: Path) -> None:
    marker = out_dir / f".extracted_{archive.name}"
    if marker.exists():
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    print(f"  extracting {archive.name} -> {out_dir}")
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(out_dir)
    elif name.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archive) as tf:
            tf.extractall(out_dir, filter="data")
    elif name.endswith((".rar", ".7z")):
        exe = seven_zip()
        if not exe:
            raise RuntimeError("7-Zip is needed to extract .rar archives (install 7-Zip)")
        subprocess.run([exe, "x", "-y", f"-o{out_dir}", str(archive)], check=True,
                       stdout=subprocess.DEVNULL)
    else:
        return
    marker.write_text("ok")
    # Some archives (e.g. STARE) contain nested .gz images; leave those to the adapters.


def kaggle_cmd() -> list[str]:
    venv_kaggle = ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin") / "kaggle"
    for cand in (venv_kaggle, venv_kaggle.with_suffix(".exe")):
        if cand.exists():
            return [str(cand)]
    if shutil.which("kaggle"):
        return ["kaggle"]
    if shutil.which("uvx"):
        return ["uvx", "kaggle"]
    raise RuntimeError("kaggle CLI not found (pip install kaggle) and ~/.kaggle/kaggle.json needed (H1)")


def src_figshare_article(src: dict, out: Path) -> list[Path]:
    meta = http_json(f"https://api.figshare.com/v2/articles/{src['id']}")
    paths = []
    for f in meta["files"]:
        paths.append(fetch(f["download_url"], out / "archives" / f["name"], f["size"]))
    (out / "archives" / f"figshare_{src['id']}.json").write_text(json.dumps(meta, indent=1))
    return paths


def src_figshare_collection(src: dict, out: Path) -> list[Path]:
    arts = http_json(f"https://api.figshare.com/v2/collections/{src['id']}/articles?page_size=1000")
    paths = []
    print(f"  collection {src['id']}: {len(arts)} articles")
    for a in arts:
        paths += src_figshare_article({"id": a["id"]}, out)
    return paths


def src_mendeley(src: dict, out: Path) -> list[Path]:
    files = http_json(
        f"https://data.mendeley.com/public-api/datasets/{src['id']}/files?folder_id=root&version={src['version']}")
    paths = []
    for f in files:
        cd = f["content_details"]
        paths.append(fetch(cd["download_url"], out / "archives" / f["filename"], cd["size"]))
    (out / "archives" / "mendeley_files.json").write_text(json.dumps(files, indent=1))
    return paths


def src_kaggle_dataset(src: dict, out: Path) -> list[Path]:
    arch = out / "archives"
    arch.mkdir(parents=True, exist_ok=True)
    slug = src["ref"].split("/")[-1]
    target = arch / f"{slug}.zip"
    if not target.exists():
        subprocess.run(kaggle_cmd() + ["datasets", "download", src["ref"], "-p", str(arch)], check=True)
    return [target]


def src_kaggle_competition(src: dict, out: Path) -> list[Path]:
    arch = out / "archives"
    arch.mkdir(parents=True, exist_ok=True)
    target = arch / f"{src['ref']}.zip"
    if not target.exists():
        subprocess.run(kaggle_cmd() + ["competitions", "download", "-c", src["ref"], "-p", str(arch)], check=True)
    return [target]


def src_url(src: dict, out: Path) -> list[Path]:
    name = src.get("filename") or src["url"].rstrip("/").split("/")[-1]
    return [fetch(src["url"], out / "archives" / name)]


HANDLERS = {
    "figshare_article": src_figshare_article,
    "figshare_collection": src_figshare_collection,
    "mendeley": src_mendeley,
    "kaggle_dataset": src_kaggle_dataset,
    "kaggle_competition": src_kaggle_competition,
    "url": src_url,
}


def dataset_dir(key: str, spec: dict, raw_root: Path) -> Path:
    return raw_root / "adult" / key if spec.get("domain") == "adult" else raw_root / key


def already_extracted(out: Path) -> bool:
    """A previous run downloaded and extracted this dataset (its archives may have been deleted to save space)."""
    prev = out / "_download.json"
    try:
        ok = prev.exists() and json.loads(prev.read_text()).get("ok")
    except (OSError, ValueError):
        ok = False
    return bool(ok) and any((out / "extracted").glob(".extracted_*"))


def download_one(key: str, spec: dict, raw_root: Path, do_extract: bool, force: bool = False) -> dict:
    out = dataset_dir(key, spec, raw_root)
    status = {"key": key, "status": spec.get("status"), "dir": str(out.relative_to(ROOT)), "ok": False,
              "files": [], "error": None, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if not force and already_extracted(out):
        status.update(ok=True, files=json.loads((out / "_download.json").read_text()).get("files", []))
        print(f"[{key}] already downloaded and extracted - skipping (--force downloads it again)")
        return status
    if not spec.get("sources"):
        manual = sorted((out / "archives").glob("*")) if (out / "archives").exists() else []
        manual = [p for p in manual if p.suffix.lower() in (".zip", ".tar", ".rar", ".7z", ".tgz", ".gz")]
        if manual:  # archive placed by hand (e.g. a browser download, manual step H5)
            if do_extract:
                for p in manual:
                    extract(p, out / "extracted")
            status.update(ok=True, files=[str(p.relative_to(ROOT)) for p in manual], error=None)
            print(f"[{key}] using manually placed archive(s): {[p.name for p in manual]}")
            (out / "_download.json").write_text(json.dumps(status, indent=1))
            return status
        status["error"] = "no public download source configured (optional / manual step)"
        print(f"[{key}] skipped: {status['error']}")
        return status
    # Human-provided data (e.g. DRIVE from the official site, H3) takes precedence.
    if out.exists() and any(p for p in out.iterdir() if not p.name.startswith(("_", ".", "archives"))) \
            and not (out / "archives").exists():
        status.update(ok=True, files=["(human-provided)"])
        print(f"[{key}] human-provided data found, not downloading")
        return status
    print(f"[{key}] downloading into {out}")
    try:
        paths: list[Path] = []
        for src in spec["sources"]:
            paths += HANDLERS[src["type"]](src, out)
        if do_extract:
            for p in paths:
                if p.suffix.lower() in (".zip", ".tar", ".rar", ".7z", ".tgz", ".gz"):
                    extract(p, out / "extracted")
        status.update(ok=True, files=[str(p.relative_to(ROOT)) for p in paths])
    except Exception as exc:  # noqa: BLE001 - log and continue (B0.5)
        status["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[{key}] FAILED: {status['error']}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "_download.json").write_text(json.dumps(status, indent=1))
    return status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--config", default=str(ROOT / "configs" / "datasets.yaml"))
    ap.add_argument("--no-extract", action="store_true")
    ap.add_argument("--force", action="store_true", help="download again even if already extracted")
    args = ap.parse_args()
    cfg = load_yaml(Path(args.config))
    raw_root = ROOT / cfg.get("raw_root", "data/raw")
    keys = args.keys or list(cfg["datasets"])
    summary_path = raw_root / "_download_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for key in keys:
        summary[key] = download_one(key, cfg["datasets"][key], raw_root, not args.no_extract, force=args.force)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=1))
    print("\nSummary:")
    for key, st in summary.items():
        print(f"  {key:10s} {'OK ' if st['ok'] else 'MISSING'} {st.get('error') or ''}")


if __name__ == "__main__":
    main()

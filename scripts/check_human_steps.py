#!/usr/bin/env python3
"""Report which of the manual setup steps (CLAUDE.md B1, H1-H6) are done.

    python scripts/check_human_steps.py            # table
    python scripts/check_human_steps.py --json     # JSON on stdout
    python scripts/check_human_steps.py --online   # also query the Kaggle API (H1 terms, H2 rules)
    python scripts/check_human_steps.py --strict   # exit 1 when a required step (H1, H3, H6) is not done

The report is also written to data/interim/human_steps.json. The script is informational: it always
exits 0 unless --strict is given. Standard library only (torch is probed in the project venv via a
subprocess), so it runs before `setup`. Secrets are never printed: only the presence of the Kaggle
username/key is reported.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif", ".bmp", ".ppm"})
CZECH_KAGGLE_REF = "jananowakova/retinal-image-dataset-of-infants-and-rop"
APTOS_COMPETITION = "aptos2019-blindness-detection"
DRIVE_MIRROR_REF = "andrewmvd/drive-digital-retinal-images-for-vessel-extraction"
IMAGE_COUNT_CAP = 200_000

KaggleProbe = Callable[[Sequence[str]], "tuple[bool, str]"]


@dataclass
class StepResult:
    """Outcome of one manual setup step."""

    id: str
    title: str
    optional: bool
    done: bool
    status: str  # "done" | "partial" | "not done"
    detail: str
    action: str
    info: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------
def count_images(folder: Path, cap: int = IMAGE_COUNT_CAP) -> int:
    """Number of image files under `folder` (recursive, archives ignored), stopping at `cap`."""
    if not folder.is_dir():
        return 0
    n = 0
    for _dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for name in filenames:
            if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                n += 1
                if n >= cap:
                    return n
    return n


def read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def show(path: Path, root: Path, home: Path) -> str:
    """Display a path relative to the repo root or home (no absolute user paths in the report)."""
    for base, prefix in ((root, ""), (home, "~/")):
        try:
            return prefix + path.resolve().relative_to(base.resolve()).as_posix()
        except (ValueError, OSError):
            continue
    return str(path)


def venv_python(root: Path) -> Path:
    return root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def kaggle_executable(root: Path) -> list[str] | None:
    base = root / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    for cand in (base / "kaggle.exe", base / "kaggle"):
        if cand.is_file():
            return [str(cand)]
    found = shutil.which("kaggle")
    return [found] if found else None


def make_kaggle_probe(root: Path) -> KaggleProbe:
    """Run a read-only kaggle CLI command; returns (ok, last output line)."""

    def probe(args: Sequence[str]) -> tuple[bool, str]:
        exe = kaggle_executable(root)
        if exe is None:
            return False, "kaggle CLI not installed (it is in ml/requirements.txt; run setup)"
        try:
            res = subprocess.run([*exe, *args], capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"{type(exc).__name__}: {exc}"
        text = (res.stdout + "\n" + res.stderr).strip().splitlines()
        last = text[-1].strip() if text else ""
        return res.returncode == 0, last[:300]

    return probe


def probe_nvidia_smi() -> dict:
    """{"ok", "name", "driver", "memory_mib"} from nvidia-smi, or {"ok": False, "error"}."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"ok": False, "error": "nvidia-smi not found on PATH (NVIDIA driver not installed?)"}
    try:
        res = subprocess.run(
            [exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    lines = [ln for ln in res.stdout.strip().splitlines() if ln.strip()]
    if res.returncode != 0 or not lines:
        return {"ok": False, "error": (res.stderr or res.stdout).strip()[:300] or f"exit code {res.returncode}"}
    parts = [p.strip() for p in lines[0].split(",")]
    info: dict = {"ok": True, "name": parts[0], "driver": parts[1] if len(parts) > 1 else ""}
    try:
        info["memory_mib"] = int(float(parts[2]))
    except (IndexError, ValueError):
        info["memory_mib"] = None
    return info


TORCH_PROBE_CODE = r"""
import json
out = {}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = torch.version.cuda
    out["cuda_available"] = bool(torch.cuda.is_available())
    if out["cuda_available"]:
        out["device"] = torch.cuda.get_device_name(0)
        out["capability"] = list(torch.cuda.get_device_capability(0))
        try:
            # 4 ones doubled and summed = 8: proves a CUDA kernel actually runs on this GPU (e.g. sm_120)
            out["kernel_ok"] = float((torch.ones(4, device="cuda") * 2).sum().item()) == 8.0
        except Exception as exc:
            out["kernel_ok"] = False
            out["error"] = f"{type(exc).__name__}: {exc}"
except Exception as exc:
    out["error"] = f"{type(exc).__name__}: {exc}"
print("@@TORCH@@" + json.dumps(out))
"""


def make_torch_probe(root: Path) -> Callable[[], dict]:
    """Probe torch/CUDA in the project venv (falls back to the current interpreter)."""

    def probe() -> dict:
        py = venv_python(root)
        python = str(py) if py.is_file() else sys.executable
        try:
            res = subprocess.run([python, "-c", TORCH_PROBE_CODE], capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.SubprocessError) as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        for line in res.stdout.splitlines():
            if line.startswith("@@TORCH@@"):
                try:
                    return json.loads(line[len("@@TORCH@@"):])
                except ValueError:
                    break
        return {"error": (res.stderr.strip().splitlines() or ["torch probe failed"])[-1][:300]}

    return probe


# --------------------------------------------------------------------------------------------
# Checks H1-H6
# --------------------------------------------------------------------------------------------
def check_h1(home: Path, env: Mapping[str, str], online: bool, kaggle_probe: KaggleProbe | None) -> StepResult:
    action = ("Create a free Kaggle account, accept the Czech ROP dataset terms "
              f"(kaggle.com/datasets/{CZECH_KAGGLE_REF}), create an API token (Settings -> API) and save "
              "kaggle.json in ~/.kaggle/")
    title = "Kaggle account + ~/.kaggle/kaggle.json"
    cfg_dir = Path(env["KAGGLE_CONFIG_DIR"]) if env.get("KAGGLE_CONFIG_DIR") else home / ".kaggle"
    path = cfg_dir / "kaggle.json"
    try:
        shown = "~/" + path.resolve().relative_to(home.resolve()).as_posix()
    except (ValueError, OSError):
        shown = str(path)
    info: dict = {"path": shown}
    found, detail = False, ""
    if path.is_file():
        data = read_json(path)
        if data and data.get("username") and data.get("key"):
            found = True
            detail = f"{info['path']} found (username and key present)"
            if os.name != "nt":
                try:
                    if path.stat().st_mode & 0o077:
                        detail += "; tip: chmod 600 it (Kaggle warns about readable credentials)"
                except OSError:
                    pass
        else:
            detail = f"{info['path']} exists but is not valid JSON with 'username' and 'key'"
    elif env.get("KAGGLE_USERNAME") and env.get("KAGGLE_KEY"):
        found = True
        detail = "KAGGLE_USERNAME / KAGGLE_KEY environment variables set"
    else:
        detail = f"{info['path']} not found"
    done = found
    if online and found and kaggle_probe is not None:
        ok, msg = kaggle_probe(["datasets", "files", CZECH_KAGGLE_REF])
        info["online"] = ok
        if ok:
            detail += "; Kaggle API reachable and Czech dataset listable"
        else:
            done = False
            detail += f"; Kaggle API check failed: {msg}"
    status = "done" if done else ("partial" if found else "not done")
    return StepResult("H1", title, False, done, status, detail, action, info)


def check_h2(root: Path, online: bool, kaggle_probe: KaggleProbe | None) -> StepResult:
    title = "APTOS 2019 competition rules accepted (optional)"
    action = (f"Join the APTOS 2019 competition on kaggle.com (kaggle.com/c/{APTOS_COMPETITION}) to accept its "
              "rules, then run `python scripts/run.py data`")
    folder = root / "data" / "raw" / "adult" / "aptos"
    n = count_images(folder)
    info: dict = {"images": n}
    if n:
        return StepResult("H2", title, True, True, "done", f"{n} image files in data/raw/adult/aptos", action, info)
    detail = "no images in data/raw/adult/aptos"
    if online and kaggle_probe is not None:
        ok, msg = kaggle_probe(["competitions", "files", APTOS_COMPETITION])
        info["online"] = ok
        if ok:
            return StepResult("H2", title, True, True, "done",
                              detail + "; competition files accessible (rules accepted) - download with "
                              "`python scripts/run.py data`", action, info)
        detail += f"; competition not accessible: {msg}"
    else:
        detail += " (use --online to check competition access)"
    return StepResult("H2", title, True, False, "not done", detail, action, info)


def check_h3(root: Path) -> StepResult:
    title = "DRIVE in data/raw/adult/drive"
    action = ("Sign in on drive.grand-challenge.org, join the DRIVE challenge, download the dataset and extract it "
              "into data/raw/adult/drive/ "
              f"(a public Kaggle mirror, {DRIVE_MIRROR_REF}, is used by `make data` as a fallback)")
    folder = root / "data" / "raw" / "adult" / "drive"
    n = count_images(folder)
    status_json = read_json(folder / "_download.json") or {}
    info: dict = {"images": n}
    if n == 0:
        detail = "DRIVE images not found in data/raw/adult/drive"
        if status_json.get("error"):
            detail += f" (last download attempt: {status_json['error']})"
        return StepResult("H3", title, False, False, "not done", detail, action, info)
    files = [str(f) for f in status_json.get("files", [])]
    # The downloader writes archives/ (and lists archives/... in _download.json) only for the public
    # Kaggle mirror; an official copy is a human-provided folder without that marker.
    if (folder / "archives").is_dir() or any("archives" in f for f in files):
        info["source"] = "mirror"
        detail = (f"{n} image files (images, masks); data present from a public mirror ({DRIVE_MIRROR_REF}); "
                  "official registration not done")
        action += "; to switch, replace the mirror copy (including archives/) with the official files"
        return StepResult("H3", title, False, False, "partial", detail, action, info)
    if "(human-provided)" in files:
        source_txt = "official download (human-provided)"
    else:
        source_txt = "human-provided files (assumed official download)"
    info["source"] = "official"
    detail = f"{n} image files (images, masks); source: {source_txt}"
    return StepResult("H3", title, False, True, "done", detail, action, info)


def check_h4(root: Path, env: Mapping[str, str]) -> StepResult:
    title = "RETFound weights (optional, strategy S2)"
    action = ("Sign in on huggingface.co, accept the access form of YukunZhou/RETFound_mae_natureCFP (the weights "
              "linked from the official RETFound_MAE GitHub), download RETFound_mae_natureCFP.pth, then run "
              "`python scripts/fetch_retfound.py` (copies it to models/pretrained/ and checks it loads; "
              "RETFOUND_WEIGHTS=<path> also works). Without them S2 is skipped and S1, S3, S4 still run "
              "(CLAUDE.md B13)")
    env_path = env.get("RETFOUND_WEIGHTS")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            size_mb = p.stat().st_size / 1e6
            return StepResult("H4", title, True, True, "done",
                              f"RETFOUND_WEIGHTS -> {p.name} ({size_mb:.0f} MB)", action, {"path": str(p)})
        return StepResult("H4", title, True, False, "not done",
                          f"RETFOUND_WEIGHTS is set but the file was not found: {env_path}", action, {})
    folder = root / "models" / "pretrained"
    cands = sorted(
        p for p in (folder.iterdir() if folder.is_dir() else [])
        if p.is_file() and p.name.lower().startswith("retfound") and p.suffix.lower() == ".pth"
    )
    if cands:
        return StepResult("H4", title, True, True, "done", f"models/pretrained/{cands[0].name}", action,
                          {"path": show(cands[0], root, root)})
    return StepResult("H4", title, True, False, "not done",
                      "no models/pretrained/RETFound*.pth and RETFOUND_WEIGHTS not set", action, {})


def check_h5(root: Path) -> StepResult:
    title = "Macretina in data/raw/macretina (optional)"
    action = ("Open the figshare link in the Data Availability statement of the Macretina paper (PMC12808750) in a "
              "browser, download Macretina.zip into data/raw/macretina/archives/ and run `python scripts/run.py data`")
    n = count_images(root / "data" / "raw" / "macretina")
    if n:
        return StepResult("H5", title, True, True, "done", f"{n} image files in data/raw/macretina", action,
                          {"images": n})
    return StepResult("H5", title, True, False, "not done", "no images in data/raw/macretina", action, {"images": 0})


def check_h6(root: Path, nvidia: dict, torch_info: dict | None) -> StepResult:
    title = "NVIDIA driver + CUDA torch + configs/gpu_profile.yaml"
    action = ("Install the NVIDIA driver, run `python scripts/run.py setup` (CUDA 12.8 torch) and then "
              "`make gpu-check` / `python scripts/run.py gpu-check` to write configs/gpu_profile.yaml")
    parts: list[str] = []
    smi_ok = bool(nvidia.get("ok"))
    if smi_ok:
        mem = f", {nvidia['memory_mib']} MiB" if nvidia.get("memory_mib") else ""
        parts.append(f"{nvidia.get('name', 'GPU')} (driver {nvidia.get('driver', '?')}{mem})")
    else:
        parts.append(f"nvidia-smi: {nvidia.get('error', 'not available')}")
    torch_ok = False
    if torch_info is None:
        parts.append("torch check skipped")
    elif torch_info.get("torch"):
        cuda_ok = bool(torch_info.get("cuda_available"))
        kernel_ok = bool(torch_info.get("kernel_ok"))
        torch_ok = cuda_ok and kernel_ok
        txt = f"torch {torch_info['torch']} (CUDA {torch_info.get('cuda') or 'none'})"
        if not cuda_ok:
            txt += " - torch.cuda.is_available() is False"
        elif not kernel_ok:
            txt += f" - CUDA kernel test failed: {torch_info.get('error', 'unknown error')}"
        else:
            txt += " - CUDA works"
        parts.append(txt)
    else:
        parts.append(f"torch not importable: {torch_info.get('error', 'unknown error')}")
    profile = root / "configs" / "gpu_profile.yaml"
    profile_ok = profile.is_file()
    parts.append("configs/gpu_profile.yaml present" if profile_ok else "configs/gpu_profile.yaml missing")
    checks = [smi_ok, torch_ok, profile_ok]
    done = all(checks)
    if smi_ok and torch_ok and not profile_ok:
        action = ("Driver and CUDA torch work: run `make gpu-check` (or `python scripts/run.py gpu-check`) "
                  "to write configs/gpu_profile.yaml")
    elif smi_ok and not torch_ok:
        action = ("The NVIDIA driver works but CUDA torch does not: run `python scripts/run.py setup "
                  "--reinstall-torch` (CUDA 12.8 wheels), then `make gpu-check`")
    status = "done" if done else ("partial" if any(checks) else "not done")
    info = {"nvidia_smi": nvidia, "torch": torch_info, "gpu_profile": profile_ok}
    return StepResult("H6", title, False, done, status, "; ".join(parts), action, info)


def run_checks(
    root: Path = ROOT,
    home: Path | None = None,
    env: Mapping[str, str] | None = None,
    online: bool = False,
    check_torch: bool = True,
    nvidia_probe: Callable[[], dict] | None = None,
    torch_probe: Callable[[], dict] | None = None,
    kaggle_probe: KaggleProbe | None = None,
) -> list[StepResult]:
    """Run H1-H6. Probes are injectable for tests; defaults query the real system."""
    home = home if home is not None else Path.home()
    env = env if env is not None else os.environ
    kprobe = kaggle_probe or (make_kaggle_probe(root) if online else None)
    nvidia = (nvidia_probe or probe_nvidia_smi)()
    torch_info = (torch_probe or make_torch_probe(root))() if check_torch else None
    return [
        check_h1(home, env, online, kprobe),
        check_h2(root, online, kprobe),
        check_h3(root),
        check_h4(root, env),
        check_h5(root),
        check_h6(root, nvidia, torch_info),
    ]


def to_report(results: Sequence[StepResult], online: bool = False) -> dict:
    required = [r for r in results if not r.optional]
    return {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": "scripts/check_human_steps.py (CLAUDE.md B1)",
        "online_checks": online,
        "required_done": all(r.done for r in required),
        "all_done": all(r.done for r in results),
        "steps": [asdict(r) for r in results],
    }


def format_table(results: Sequence[StepResult]) -> str:
    lines = ["Manual setup steps (CLAUDE.md B1)", "", f"{'ID':<4}{'KIND':<10}{'STATUS':<10}STEP"]
    lines.append("-" * 78)
    for r in results:
        lines.append(f"{r.id:<4}{'optional' if r.optional else 'required':<10}{r.status.upper():<10}{r.title}")
        lines.append(f"{'':<24}{r.detail}")
    todo = [r for r in results if not r.done]
    if todo:
        lines += ["", "Next actions:"]
        for r in todo:
            lines.append(f"  {r.id}{' (optional)' if r.optional else ''}: {r.action}")
    else:
        lines += ["", "All manual setup steps are done."]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Report which manual setup steps (CLAUDE.md B1, H1-H6) are done.")
    ap.add_argument("--json", action="store_true", help="print the JSON report instead of the table")
    ap.add_argument("--online", action="store_true", help="also query the Kaggle API (H1 terms, H2 rules)")
    ap.add_argument("--strict", action="store_true", help="exit 1 if a required step (H1, H3, H6) is not done")
    ap.add_argument("--no-torch", action="store_true", help="skip the (slow) torch/CUDA probe")
    ap.add_argument("--out", default=None, help="report path (default data/interim/human_steps.json)")
    ap.add_argument("--no-write", action="store_true", help="do not write the JSON report")
    ap.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    args = ap.parse_args(list(argv) if argv is not None else None)
    try:
        sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

    root = Path(args.root).resolve()
    results = run_checks(root=root, online=args.online, check_torch=not args.no_torch)
    report = to_report(results, online=args.online)
    if not args.no_write:
        out = Path(args.out) if args.out else root / "data" / "interim" / "human_steps.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=1))
    else:
        print(format_table(results))
        if not args.no_write:
            print(f"\nReport written to {show(out, root, Path.home())}")
    if args.strict and not report["required_done"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

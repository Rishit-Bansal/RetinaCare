"""Run every training job of configs/experiments.yaml on the local GPU, one at a time (CLAUDE.md B12).

* Order follows B12: vessel stages 1-2 -> severity baseline -> pseudo-labels -> soft-label severity -> SimCLR.
* Resumable: runs with models/runs/<name>/DONE are skipped; an interrupted run is continued with --resume
  (checkpoint every epoch, see ropnet.train.common). Pseudo-label rounds are skipped when their output exists.
* A failed run is logged and the queue continues; runs whose --init checkpoint is missing are skipped with a reason.
* A finished SimCLR run is stale when an adult dataset entered the manifest after it was pretrained (e.g. APTOS after
  manual step H2): it is moved to models/runs/_superseded/ and re-run, and so is every run initialised from it.
* Runs marked `requires: retfound` (strategy S2) run only when models/pretrained/RETFound*.pth exists (manual step H4).
* Status of every run is written to models/runs/_train_all_status.json (read by eval_all.py / make_model_card.py).

Usage:
    python scripts/train_all.py [--resume] [--only a,b] [--from NAME] [--kinds seg,severity] [--dry-run] [--force]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from ropnet.config import RUNS, load_config  # noqa: E402

MODULES = {"severity": "ropnet.train.train_severity", "seg": "ropnet.train.train_seg",
           "pseudo": "ropnet.train.pseudo_label", "simclr": "ropnet.train.simclr"}
STATUS = RUNS / "_train_all_status.json"
LOG = RUNS / "_train_all.log"


def python_exe() -> str:
    for cand in (ROOT / ".venv" / "Scripts" / "python.exe", ROOT / ".venv" / "bin" / "python"):
        if cand.exists():
            return str(cand)
    return sys.executable


def to_flags(args: dict) -> list[str]:
    out: list[str] = []
    for k, v in args.items():
        if v is None or v is False:
            continue
        if v is True:
            out.append(f"--{k}")
        elif isinstance(v, (list, tuple)):
            out += [f"--{k}", *[str(x) for x in v]]
        else:
            out += [f"--{k}", str(v)]
    return out


def shown_path(path: str) -> str:
    """Path as written into reports: repo-relative, or only the file name (never a local folder)."""
    p = Path(path).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.name


def with_retfound(run: dict, weights: str) -> dict:
    """Copy of ``run`` with every "{retfound}" in its args replaced by the RETFound weights path (repo-relative)."""
    p = Path(weights)
    rel = p.relative_to(ROOT).as_posix() if p.is_absolute() and p.is_relative_to(ROOT) else str(weights)
    args = {k: v.replace("{retfound}", rel) if isinstance(v, str) else v for k, v in run["args"].items()}
    return {**run, "args": args}


def adult_datasets_now() -> set[str]:
    m = ROOT / "data" / "interim" / "manifest.parquet"
    if not m.exists():
        return set()
    import pandas as pd

    df = pd.read_parquet(m, columns=["dataset", "domain"])
    return set(df.loc[df.domain == "adult", "dataset"].unique())


def stale_reason(run: dict, adult_now: set[str]) -> str | None:
    """Why a finished SimCLR run no longer matches the data (new adult dataset in the manifest), else None."""
    card_p = RUNS / run["name"] / "model_card.json"
    if run["kind"] != "simclr" or not is_done(run) or not card_p.exists():
        return None
    used = set((json.loads(card_p.read_text()).get("data") or {}).get("n_images") or {})
    new = sorted(adult_now - used)
    return f"adult data added after pretraining: {', '.join(new)}" if new and used else None


def init_run(run: dict) -> str | None:
    """Name of the run whose checkpoint initialises ``run`` (models/runs/<name>/...), if any."""
    val = str(run["args"].get("init") or run["args"].get("model") or "")
    parts = Path(val.split(":", 1)[-1]).parts
    return parts[2] if len(parts) >= 3 and parts[0] == "models" and parts[1] == "runs" else None


def supersede(name: str) -> Path:
    """Move a finished run aside (kept for the record) so it can be re-run from scratch."""
    dst = RUNS / "_superseded" / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    (RUNS / name).rename(dst)
    return dst


def is_done(run: dict) -> bool:
    if run["kind"] == "pseudo":
        out = ROOT / "data" / "processed" / f"pseudo_r{run['args']['round']}"
        return (out / "pseudo_meta.json").exists() or (out / "STOPPED.json").exists()
    return (RUNS / run["name"] / "DONE").exists()


def missing_inputs(run: dict) -> list[str]:
    """Checkpoints this run needs from earlier runs (--init / --model / simclr:...)."""
    miss = []
    for key in ("init", "model"):
        val = run["args"].get(key)
        if not val:
            continue
        path = str(val)
        if path in ("imagenet", "none"):
            continue
        for prefix in ("simclr:", "weights:"):
            path = path.split(prefix, 1)[-1]
        if not (ROOT / path).exists():
            miss.append(path)
            continue
        parts = Path(path).parts
        if len(parts) >= 3 and parts[0] == "models" and parts[1] == "runs" and not (RUNS / parts[2] / "DONE").exists():
            miss.append(f"{path} (run {parts[2]} not finished: no DONE marker)")
    root = run["args"].get("pseudo-root")
    if root and not ((ROOT / root / "pseudo_meta.json").exists()):
        miss.append(f"{root}/pseudo_meta.json")
    if root and (ROOT / root / "STOPPED.json").exists():
        miss.append(f"{root} stopped (held-out Dice dropped)")
    return miss


def build_cmd(run: dict, resume: bool) -> list[str]:
    cmd = [python_exe(), "-m", MODULES[run["kind"]], *to_flags(run["args"])]
    if run["kind"] != "pseudo":
        cmd += ["--run-name", run["name"]]
        if resume and (RUNS / run["name"] / "last.pt").exists():
            cmd.append("--resume")
    return cmd


DRY = False


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if DRY:
        return
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("--resume", action="store_true", help="continue interrupted runs from last.pt (default on)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated run names")
    ap.add_argument("--from", dest="start", default="", help="start at this run name")
    ap.add_argument("--kinds", default="", help="comma-separated kinds (seg, pseudo, severity, simclr)")
    ap.add_argument("--force", action="store_true", help="re-run even if DONE")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stop-on-error", action="store_true")
    args, passthrough = ap.parse_known_args()
    resume = not args.no_resume
    global DRY
    DRY = args.dry_run
    cfg = load_config(ROOT / args.config)
    runs = cfg["runs"]
    if args.start:
        names = [r["name"] for r in runs]
        runs = runs[names.index(args.start):]
    if args.only:
        keep = set(args.only.split(","))
        runs = [r for r in runs if r["name"] in keep]
    if args.kinds:
        kinds = set(args.kinds.split(","))
        runs = [r for r in runs if r["kind"] in kinds]
    status = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    retfound = sorted(glob.glob(str(ROOT / cfg.get("retfound", {}).get("weights_glob", "models/pretrained/RETFound*.pth"))))
    if os.environ.get("RETFOUND_WEIGHTS") and Path(os.environ["RETFOUND_WEIGHTS"]).is_file():
        retfound = [os.environ["RETFOUND_WEIGHTS"], *retfound]  # same override as check_human_steps.py (H4)
    status["_S2_retfound"] = {"state": "available" if retfound else "not_run",
                              "reason": "weights found: " + ", ".join(map(shown_path, retfound)) if retfound
                              else cfg.get("retfound", {}).get("status_if_missing", "RETFound weights not available")}
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MLFLOW_DISABLE_AGENT_HINT="1")
    adult_now = adult_datasets_now()
    stale: set[str] = set()
    for run in runs:
        name = run["name"]
        why = stale_reason(run, adult_now)
        if why is None and init_run(run) in stale and is_done(run):
            why = f"initialised from re-run {init_run(run)}"
        if why:
            stale.add(name)
            log(f"stale {name}: {why}" + ("" if args.dry_run else f" -> moved to {supersede(name)}"))
            if args.dry_run:
                continue
        if run.get("requires") == "retfound":
            if not retfound:
                reason = cfg.get("retfound", {}).get("status_if_missing", "RETFound weights not available")
                log(f"skip {name}: {reason}")
                status[name] = {"state": "skipped", "reason": reason, "time": time.strftime('%F %T')}
                continue
            run = with_retfound(run, retfound[0])
        if is_done(run) and not args.force:
            log(f"skip {name}: already done")
            status[name] = {**status.get(name, {}), "state": "done"}
            continue
        miss = missing_inputs(run)
        if miss:
            log(f"skip {name}: missing inputs {miss}")
            status[name] = {"state": "skipped", "reason": f"missing inputs: {miss}", "time": time.strftime('%F %T')}
            if not args.dry_run:
                STATUS.write_text(json.dumps(status, indent=1))
            continue
        cmd = build_cmd(run, resume) + (["--force"] if args.force and run["kind"] != "pseudo" else []) + passthrough
        log(f"start {name}: {' '.join(cmd)}")
        if args.dry_run:
            continue
        t0 = time.time()
        status[name] = {"state": "running", "cmd": cmd, "started": time.strftime('%F %T')}
        STATUS.write_text(json.dumps(status, indent=1))
        rc = subprocess.call(cmd, cwd=ROOT, env=env)
        dt = time.time() - t0
        state = "done" if rc == 0 and is_done(run) else ("stopped" if rc == 0 else "failed")
        status[name] = {"state": state, "returncode": rc, "minutes": round(dt / 60, 1),
                        "finished": time.strftime('%F %T'), "cmd": cmd}
        STATUS.write_text(json.dumps(status, indent=1))
        log(f"end {name}: {state} (rc={rc}, {dt / 60:.1f} min)")
        if state == "failed" and args.stop_on_error:
            sys.exit(rc or 1)
    if args.dry_run:
        return
    log("queue finished: " + ", ".join(f"{k}={v['state']}" for k, v in status.items() if not k.startswith("_")))


if __name__ == "__main__":
    main()

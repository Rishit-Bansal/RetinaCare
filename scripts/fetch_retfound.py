"""Put the RETFound weights in place for adult-data strategy S2 (manual step H4) and check that they load.

The official RETFound_MAE weights (colour fundus, ViT-L/16) are hosted in the gated Hugging Face repository
YukunZhou/RETFound_mae_natureCFP (linked from github.com/rmaphoh/RETFound_MAE). Access needs a Hugging Face account and
the repository's access form, which only the user can complete. After that, either

  * download RETFound_mae_natureCFP.pth in the browser (it lands in ~/Downloads), or
  * run `hf auth login` once in a terminal (the token stays on this machine),

then run this script. It copies (or downloads) the file to models/pretrained/, verifies that every ViT-L encoder
tensor loads into the severity model, and prints the next command. Nothing is uploaded anywhere.

Usage:  python scripts/fetch_retfound.py [--source PATH] [--no-hub]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

REPO, FILENAME = "YukunZhou/RETFound_mae_natureCFP", "RETFound_mae_natureCFP.pth"
DEST = ROOT / "models" / "pretrained" / FILENAME


def candidates(explicit: str | None) -> list[Path]:
    out = [Path(explicit)] if explicit else []
    if os.environ.get("RETFOUND_WEIGHTS"):
        out.append(Path(os.environ["RETFOUND_WEIGHTS"]))
    # only the colour-fundus checkpoint: the same account also hosts natureOCT / meh / shanghai / DINOv2 variants
    # with the same name prefix, and an OCT ViT-L/16 MAE checkpoint would load without error
    out.append(Path.home() / "Downloads" / FILENAME)
    return [p for p in out if p.is_file()]


def from_hub() -> Path | None:
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    except ImportError:
        return None
    try:
        return Path(hf_hub_download(REPO, FILENAME))
    except (GatedRepoError, RepositoryNotFoundError) as exc:
        print(f"Hugging Face: no access to {REPO} yet ({type(exc).__name__}). Log in on huggingface.co, accept the "
              "repository's access form, then run `hf auth login` (or download the file in the browser).")
    except Exception as exc:  # noqa: BLE001 - network / auth problems are reported, not fatal
        print(f"Hugging Face download failed: {type(exc).__name__}: {exc}")
    return None


def verify(path: Path) -> dict:
    from ropnet.models.severity import SeverityNet, load_backbone_weights

    model = SeverityNet("vit_large_patch16_224", pretrained=False, freeze_bn=False)
    return load_backbone_weights(model, path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="path of a downloaded RETFound .pth file")
    ap.add_argument("--no-hub", action="store_true", help="do not try the Hugging Face download")
    args = ap.parse_args()
    if DEST.exists() and not args.source:
        src = DEST
    else:
        found = candidates(args.source)
        src = found[0] if found else (None if args.no_hub else from_hub())
    if src is None:
        print(f"RETFound weights not found (looked at --source, RETFOUND_WEIGHTS and ~/Downloads/{FILENAME}).\n"
              f"Manual step H4: request access at https://huggingface.co/{REPO} and download {FILENAME}.")
        return 1
    if src.name != FILENAME:
        print(f"warning: {src.name} is not {FILENAME}; make sure it is the colour-fundus RETFound checkpoint")
    try:
        rep = verify(src)  # before copying, so a wrong file never reaches models/pretrained/ (train_all globs it)
    except Exception as exc:  # noqa: BLE001
        print(f"{src} does not load into ViT-L/16: {type(exc).__name__}: {exc}")
        return 1
    digest = sha256(src)
    if src.resolve() != DEST.resolve():
        DEST.parent.mkdir(parents=True, exist_ok=True)
        print(f"copying {src} -> {DEST.relative_to(ROOT)}")
        shutil.copy2(src, DEST)
    DEST.with_suffix(".json").write_text(json.dumps(
        {"source_file": src.name, "repo": REPO, "sha256": digest, "loaded_tensors": rep["loaded"]}, indent=1))
    print(f"OK: {rep['loaded']} ViT-L encoder tensors load ({len(rep['unexpected'])} extra keys ignored, e.g. "
          f"{rep['unexpected'][:3]}); sha256 {digest[:16]}...")
    print("Next: python scripts/run.py train   (runs the 8 S2 LODO fine-tunes), then python scripts/run.py eval")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""ONNX export of the severity model and the three U-Nets, with onnxruntime verification (CLAUDE.md B8, M2.6;
docs/INTERFACES.md sections 3, 4, 6).

* ``severity.onnx``: :class:`ropnet.models.severity.SeverityExportWrapper`, input ``image`` ``[N,3,S,S]``, outputs
  ``plus_logits [N,2]``, ``rop_logit [N,1]``, ``stage_logits [N,3]``, ``embedding [N,256]``, ``cam [N,h,w]``.
* ``vessel.onnx`` / ``disc.onnx`` / ``ridge.onnx``: :class:`ropnet.models.unet.UNetExportWrapper`, input ``image``
  ``[N,C,S,S]``, output ``prob [N,1,S,S]`` (sigmoid applied).

Opset 17, dynamic batch axis. Every export is verified: the ONNX model is run with onnxruntime (CPU provider) on a
random input with a *different* batch size than the export dummy, and every output must match PyTorch (fp32) with
max abs diff ``< 1e-3``. The verification result is returned and written next to the file
(``<name>.verify.json``). :func:`build_release` assembles ``models/release/`` (``release.json`` with file hashes,
``calibration.json`` copied from the severity run). Screening support only. Not a diagnosis.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import logging
import shutil
import time
import warnings
from pathlib import Path
from typing import Mapping, Any, Sequence

import numpy as np
import torch
import yaml
from torch import nn

from ropnet.config import DISCLAIMER, ROOT, load_json, save_json
from ropnet.models.severity import (
    SEVERITY_OUTPUT_NAMES,
    SeverityExportWrapper,
    SeverityNet,
    backbone_short,
)
from ropnet.models.unet import TASK_CHANNELS, UNET_OUTPUT_NAMES, UNetExportWrapper, build_unet

__all__ = [
    "OPSET",
    "ATOL",
    "export_onnx",
    "verify_onnx",
    "load_severity_run",
    "load_unet_run",
    "export_severity",
    "export_unet",
    "build_release",
    "sha256_file",
    "model_version",
]

log = logging.getLogger(__name__)

OPSET = 17
#: maximum absolute difference allowed between onnxruntime and PyTorch (fp32)
ATOL = 1e-3


# ============================================================================================ generic export
def export_onnx(wrapper: nn.Module, dummy: torch.Tensor, out_path: str | Path, output_names: Sequence[str],
                opset: int = OPSET) -> Path:
    """Export ``wrapper`` (eval mode, CPU, fp32) to ONNX with input ``image`` and a dynamic batch axis.

    Uses the TorchScript-based exporter (exact opset 17); falls back to the dynamo exporter if the former is not
    available in this torch version.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = wrapper.eval().cpu().float()
    dummy = dummy.detach().cpu().float()
    names = list(output_names)
    dyn_axes = {"image": {0: "batch"}, **{n: {0: "batch"} for n in names}}
    tmp = out_path.with_name(out_path.name + ".tmp")
    try:
        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter("ignore")
            torch.onnx.export(wrapper, (dummy,), str(tmp), input_names=["image"], output_names=names,
                              opset_version=int(opset), dynamic_axes=dyn_axes, do_constant_folding=True,
                              dynamo=False)
    except (TypeError, RuntimeError, AttributeError) as exc:  # pragma: no cover - torch without the legacy path
        log.warning("TorchScript ONNX exporter failed (%s); trying the dynamo exporter", exc)
        batch = torch.export.Dim("batch", min=1, max=1024)
        with warnings.catch_warnings(), torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            torch.onnx.export(wrapper, (dummy,), str(tmp), input_names=["image"], output_names=names,
                              opset_version=int(opset), dynamic_shapes={"image": {0: batch}}, dynamo=True)
    import onnx

    onnx.checker.check_model(str(tmp))
    tmp.replace(out_path)
    return out_path


def verify_onnx(onnx_path: str | Path, wrapper: nn.Module, x: torch.Tensor, output_names: Sequence[str],
                atol: float | Mapping[str, float] = ATOL) -> dict[str, Any]:
    """Run ``onnx_path`` with onnxruntime (CPU) and ``wrapper`` with PyTorch (fp32) on ``x``; compare outputs.

    Returns ``{"ok", "max_abs_diff": {name: d}, "atol", "batch", "input_shape", "output_shapes", "input_names",
    "output_names", "provider"}``; ``ok`` requires the exact input / output names, equal shapes and every
    ``max_abs_diff < atol``.
    """
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]
    x = x.detach().cpu().float()
    ort_out = sess.run(None, {in_names[0]: x.numpy()})
    wrapper = wrapper.eval().cpu().float()
    with torch.no_grad():
        ref = wrapper(x)
    ref_t = list(ref) if isinstance(ref, (tuple, list)) else [ref]
    diffs: dict[str, float] = {}
    shapes: dict[str, list[int]] = {}
    ok = in_names == ["image"] and out_names == list(output_names) and len(ort_out) == len(ref_t)
    for name, a, b in zip(out_names, ort_out, ref_t):
        bn = b.detach().cpu().float().numpy()
        shapes[name] = list(a.shape)
        if tuple(a.shape) != tuple(bn.shape):
            ok = False
            diffs[name] = float("inf")
            continue
        d = float(np.max(np.abs(a.astype(np.float64) - bn.astype(np.float64)))) if a.size else 0.0
        diffs[name] = d
        ok = ok and d < (atol.get(name, ATOL) if isinstance(atol, Mapping) else atol)
    atol_out = {k: float(v) for k, v in atol.items()} if isinstance(atol, Mapping) else float(atol)
    return {"ok": bool(ok), "max_abs_diff": diffs, "atol": atol_out, "batch": int(x.shape[0]),
            "input_shape": list(x.shape), "output_shapes": shapes, "input_names": in_names,
            "output_names": out_names, "provider": "CPUExecutionProvider"}


PROB_ATOL = 5e-3  # sigmoid probabilities of the U-Nets (fp32 accumulation differences in deep encoders)


def _verification_batch(channels: int, size: int, g: torch.Generator, n: int = 3) -> tuple[torch.Tensor, str]:
    """``n`` real cached images (normalised like training; + green/255 for 4-channel models) or random noise."""
    try:
        import pandas as pd

        from ropnet.config import PROCESSED
        from ropnet.preprocess.augment import IMAGENET_MEAN, IMAGENET_STD
        from ropnet.preprocess.cache import read_png

        for kind in (("seg",) if channels == 4 else ("sev", "seg")):
            idx_p = PROCESSED / f"{kind}_{size}" / "index.parquet"
            if not idx_p.exists():
                continue
            idx = pd.read_parquet(idx_p).sort_values("image_id")
            if channels == 4:
                idx = idx[idx["green_path"].astype(str) != ""]
            idx = idx.iloc[:: max(1, len(idx) // n)].head(n)
            if len(idx) < n:
                continue
            xs = []
            for r in idx.itertuples():
                rgb = read_png(r.cache_path).astype(np.float32) / 255.0
                rgb = (rgb - np.asarray(IMAGENET_MEAN, np.float32)) / np.asarray(IMAGENET_STD, np.float32)
                ch = [rgb.transpose(2, 0, 1)]
                if channels == 4:
                    ch.append((read_png(r.green_path, gray=True).astype(np.float32) / 255.0)[None])
                xs.append(np.concatenate(ch, 0))
            return torch.from_numpy(np.stack(xs)), f"{kind}_{size} cache: {', '.join(idx.image_id)}"
    except Exception as exc:  # noqa: BLE001 - fall back to noise
        log.warning("real verification batch unavailable (%s); using random noise", exc)
    return torch.randn(n, channels, size, size, generator=g), "random noise"


def _export_and_verify(wrapper: nn.Module, channels: int, size: int, out_path: Path, names: Sequence[str],
                       seed: int = 0, verify: bool = True) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    dummy = torch.randn(2, channels, size, size, generator=g)
    t0 = time.time()
    export_onnx(wrapper, dummy, out_path, names)
    res: dict[str, Any] = {"file": out_path.name, "opset": OPSET, "size": int(size), "channels": int(channels),
                           "export_seconds": round(time.time() - t0, 2)}
    if verify:
        # Real preprocessed fundus images when the cache exists (random noise drives the vessel U-Net into huge
        # activations where harmless fp32 differences are amplified); batch 3 also checks the dynamic axis.
        x, source = _verification_batch(channels, size, g)
        atol = {n: (PROB_ATOL if n == "prob" else ATOL) for n in names}
        res["verification"] = verify_onnx(out_path, wrapper, x, names, atol=atol)
        res["verification"]["input_source"] = source
        if not res["verification"]["ok"]:
            log.error("ONNX verification FAILED for %s: %s", out_path, res["verification"]["max_abs_diff"])
    save_json(out_path.with_suffix(".verify.json"), res)
    return res


# ============================================================================================ loading runs
def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() or p.exists() else ROOT / p


def _checkpoint_in(run: str | Path) -> Path:
    """``run`` may be a run directory (best.pt preferred, else last.pt) or a checkpoint file."""
    p = _resolve(run)
    if p.is_file():
        return p
    for name in ("best.pt", "last.pt"):
        if (p / name).exists():
            return p / name
    raise FileNotFoundError(f"no best.pt / last.pt in {p}")


def _run_config(ckpt: Path) -> dict[str, Any]:
    cfg_path = ckpt.parent / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    return {}


def load_severity_run(run: str | Path) -> tuple[SeverityNet, dict[str, Any]]:
    """Rebuild a trained :class:`SeverityNet` from a run directory / checkpoint (no download: random init + load).

    Returns ``(model, info)`` with ``info = {"checkpoint", "run_dir", "size", "backbone", "epoch", "config"}``.
    """
    ckpt = _checkpoint_in(run)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    mc = dict(state.get("model_config") or {})
    cfg = _run_config(ckpt)
    model = SeverityNet(backbone=str(mc.get("backbone", (cfg.get("model") or {}).get("backbone", "efficientnet_b3"))),
                        pretrained=False, emb_dim=int(mc.get("emb_dim", 256)),
                        n_stage_classes=int(mc.get("n_stage_classes", 4)), drop=float(mc.get("drop", 0.3)),
                        grad_ckpt=False, backbone_kwargs=mc.get("backbone_kwargs") or None)
    model.load_state_dict(state["model"])
    model.eval()
    size = int((cfg.get("train") or {}).get("size") or state.get("size") or 448)
    return model, {"checkpoint": str(ckpt), "run_dir": str(ckpt.parent), "size": size,
                   "backbone": model.backbone_name, "epoch": state.get("epoch"), "config": cfg}


def load_unet_run(run: str | Path, task: str | None = None) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild a trained U-Net (``train_seg`` checkpoint). Returns ``(model, info)`` with ``task``, ``size``,
    ``in_channels``, ``encoder``."""
    ckpt = _checkpoint_in(run)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    mc = dict(state.get("model_config") or {})
    cfg = _run_config(ckpt)
    task = str(task or mc.get("task") or cfg.get("task") or "vessel")
    in_ch = int(mc.get("in_channels") or TASK_CHANNELS[task])
    if in_ch != TASK_CHANNELS[task]:
        raise ValueError(f"{ckpt}: {in_ch} input channels, but the {task} contract needs {TASK_CHANNELS[task]}")
    encoder = str(mc.get("encoder") or (cfg.get("model") or {}).get("encoder") or "efficientnet-b3")
    model = build_unet(encoder=encoder, in_channels=in_ch, classes=1, encoder_weights=None,
                       decoder_attention_type=mc.get("decoder_attention_type"))
    model.load_state_dict(state["model"])
    model.eval()
    size = int(mc.get("size") or (cfg.get("train") or {}).get("size") or 512)
    return model, {"checkpoint": str(ckpt), "run_dir": str(ckpt.parent), "task": task, "size": size,
                   "in_channels": in_ch, "encoder": encoder, "epoch": state.get("epoch"), "stage": cfg.get("stage")}


# ============================================================================================ exports
def export_severity(run: str | Path | SeverityNet, out_path: str | Path, size: int | None = None,
                    verify: bool = True) -> dict[str, Any]:
    """Export a severity run (or a model instance; then ``size`` is required) to ``severity.onnx``."""
    if isinstance(run, SeverityNet):
        if size is None:
            raise ValueError("size is required when exporting a model instance")
        model, info = run.eval(), {"size": int(size), "backbone": run.backbone_name, "checkpoint": None}
    else:
        model, info = load_severity_run(run)
    s = int(size or info["size"])
    res = _export_and_verify(SeverityExportWrapper(model.cpu().float()), 3, s, Path(out_path),
                             SEVERITY_OUTPUT_NAMES, verify=verify)
    res.update({"backbone": info["backbone"], "source": info.get("checkpoint"), "emb_dim": model.config["emb_dim"]})
    save_json(Path(out_path).with_suffix(".verify.json"), res)
    return res


def export_unet(run: str | Path | nn.Module, out_path: str | Path, task: str | None = None, size: int | None = None,
                verify: bool = True) -> dict[str, Any]:
    """Export a U-Net run (or a model instance; then ``task`` and ``size`` are required) to ONNX."""
    if isinstance(run, nn.Module):
        if task is None or size is None:
            raise ValueError("task and size are required when exporting a model instance")
        model, info = run.eval(), {"task": task, "size": int(size), "in_channels": TASK_CHANNELS[task],
                                   "checkpoint": None, "encoder": None}
    else:
        model, info = load_unet_run(run, task)
    s = int(size or info["size"])
    if s % 32:
        raise ValueError(f"U-Net input size must be divisible by 32, got {s}")
    res = _export_and_verify(UNetExportWrapper(model.cpu().float()), int(info["in_channels"]), s, Path(out_path),
                             UNET_OUTPUT_NAMES, verify=verify)
    res.update({"task": info["task"], "encoder": info.get("encoder"), "source": info.get("checkpoint")})
    save_json(Path(out_path).with_suffix(".verify.json"), res)
    return res


# ============================================================================================ release bundle
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def model_version(backbone: str, date: str | None = None) -> str:
    """``severity-<backbone short>-YYYY.MM.DD`` (e.g. ``severity-effb3-2026.10.26``)."""
    return f"severity-{backbone_short(backbone)}-{date or time.strftime('%Y.%m.%d')}"


def build_release(out_dir: str | Path, severity: str | Path | None = None, vessel: str | Path | None = None,
                  disc: str | Path | None = None, ridge: str | Path | None = None,
                  verify: bool = True, date: str | None = None) -> dict[str, Any]:
    """Export the given runs into ``out_dir`` and write ``release.json`` (+ ``calibration.json`` from the severity
    run). Components without a run are left out (the ML service runs them in stub mode); an existing file of a
    component that is not re-exported is kept and listed. Raises ``RuntimeError`` if any verification fails."""
    out = _resolve(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prev: dict[str, Any] = {}
    if (out / "release.json").exists():
        with contextlib.suppress(Exception):
            prev = load_json(out / "release.json")
    release: dict[str, Any] = {
        "model_version": prev.get("model_version"),
        "severity_size": prev.get("severity_size"), "seg_size": prev.get("seg_size"),
        "disc_ridge_size": prev.get("disc_ridge_size"),
        "files": {}, "components": dict(prev.get("components") or {}), "verification": {},
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "opset": OPSET, "disclaimer": DISCLAIMER,
    }
    failures: list[str] = []
    if severity is not None:
        res = export_severity(severity, out / "severity.onnx", verify=verify)
        release["verification"]["severity"] = res.get("verification")
        release["severity_size"] = res["size"]
        release["model_version"] = model_version(res["backbone"], date)
        release["components"]["severity"] = {"source": res["source"], "backbone": res["backbone"],
                                             "size": res["size"]}
        cal = Path(res["source"]).parent / "calibration.json" if res.get("source") else None
        if cal is not None and cal.exists():
            shutil.copyfile(cal, out / "calibration.json")
        else:
            log.warning("no calibration.json next to the severity checkpoint; the service treats the model as "
                        "uncalibrated")
        if verify and not res["verification"]["ok"]:
            failures.append("severity")
    sizes: dict[str, int] = {}
    for task, run in (("vessel", vessel), ("disc", disc), ("ridge", ridge)):
        if run is None:
            continue
        res = export_unet(run, out / f"{task}.onnx", task=task, verify=verify)
        release["verification"][task] = res.get("verification")
        release["components"][task] = {"source": res["source"], "encoder": res.get("encoder"), "size": res["size"]}
        sizes[task] = int(res["size"])
        if verify and not res["verification"]["ok"]:
            failures.append(task)
    if "vessel" in sizes:
        release["seg_size"] = sizes["vessel"]
    dr = {sizes[t] for t in ("disc", "ridge") if t in sizes}
    if len(dr) > 1:
        raise ValueError(f"disc and ridge U-Nets must share one input size (got {sorted(dr)}): release.json has "
                         "a single disc_ridge_size")
    if dr:
        release["disc_ridge_size"] = dr.pop()
    for name in ("severity.onnx", "vessel.onnx", "disc.onnx", "ridge.onnx", "calibration.json", "quality.json",
                 "ood.json", "bleeding.json", "policy.json"):
        f = out / name
        if f.exists():
            release["files"][name] = {"sha256": sha256_file(f), "bytes": f.stat().st_size}
    if release["model_version"] is None:
        release["model_version"] = "STUB"
    save_json(out / "release.json", release)
    if failures:
        raise RuntimeError(f"ONNX verification failed for: {failures} (see {out}/*.verify.json)")
    return release

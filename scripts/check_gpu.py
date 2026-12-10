"""GPU check, profile choice and speed test (CLAUDE.md B12, B11 ``make gpu-check``; manual step H6).

    python scripts/check_gpu.py [--allow-cpu] [--seconds 60] [--no-speed-test] [--out configs/gpu_profile.yaml]

1. Verifies CUDA and prints the GPU name, total / free VRAM, driver version and CUDA versions (pynvml + torch).
2. Picks a profile from the FREE VRAM (B12): ``< 6 GB`` small, ``6 - < 8 GB`` medium, ``>= 8 GB`` large.
3. Writes ``configs/gpu_profile.yaml`` with the profile's table values (read by ``ropnet.config.gpu_profile()``
   and every training script).
4. Speed test (~1 minute): synthetic training steps through ``SeverityNet`` (profile size / batch, fp16 autocast +
   GradScaler, contiguous NCHW -- channels_last + fp16 is ~5x slower on this GPU, docs/INTERFACES.md section 0) and
   through the vessel U-Net (profile crop / batch). Estimates seconds per training epoch for 2,000 and 8,000 images
   and records them in the YAML. If the profile's batch runs out of memory, the next smaller profile is used.

Exit code 1 with a clear message when CUDA is unavailable, unless ``--allow-cpu`` (then the small profile with
``device: cpu`` is written).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "configs" / "gpu_profile.yaml"
GB = 1024 ** 3

#: CLAUDE.md B12 profile table (disc / ridge U-Nets use the 512 px cache at every profile).
PROFILES: dict[str, dict[str, Any]] = {
    "small": {
        "severity": {"size": 384, "batch": 4, "accum": 6, "grad_ckpt": True},
        "unet": {"size": 512, "batch": 2, "accum": 4},
        "disc_ridge": {"size": 512, "batch": 2, "accum": 4},
        "simclr": {"size": 224, "batch": 32, "backbone": "resnet18"},
    },
    "medium": {
        "severity": {"size": 448, "batch": 8, "accum": 3, "grad_ckpt": False},
        "unet": {"size": 640, "batch": 4, "accum": 2},
        "disc_ridge": {"size": 512, "batch": 4, "accum": 2},
        "simclr": {"size": 256, "batch": 64, "backbone": "efficientnet_b3"},
    },
    "large": {
        "severity": {"size": 512, "batch": 12, "accum": 2, "grad_ckpt": False},
        "unet": {"size": 768, "batch": 4, "accum": 1},
        "disc_ridge": {"size": 512, "batch": 4, "accum": 1},
        "simclr": {"size": 256, "batch": 128, "backbone": "efficientnet_b3"},
    },
}
ORDER = ("small", "medium", "large")
THRESHOLDS_GB = {"small": "< 6", "medium": "6 to < 8", "large": ">= 8"}
#: vessel U-Net training crop as a fraction of the profile size (configs/vessel.yaml: train.crop_frac)
UNET_CROP_FRAC = 0.6


def choose_profile(free_gb: float) -> str:
    """B12 thresholds on FREE VRAM: ``< 6`` small, ``6 <= free < 8`` medium, ``>= 8`` large.

    Hand check: 5.9 -> small, 6.0 -> medium, 7.99 -> medium, 8.0 -> large.
    """
    if free_gb < 6.0:
        return "small"
    if free_gb < 8.0:
        return "medium"
    return "large"


def gpu_info() -> dict[str, Any]:
    """CUDA / GPU facts from torch and pynvml (keys are None when unknown)."""
    import torch

    info: dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available()), "torch": str(torch.__version__),
                            "cuda_runtime": str(torch.version.cuda) if torch.version.cuda else None, "cudnn": None, "name": None,
                            "total_vram_gb": None, "free_vram_gb": None, "driver": None, "cuda_driver": None,
                            "compute_capability": None, "temperature_c": None}
    if not info["cuda_available"]:
        return info
    info["cudnn"] = torch.backends.cudnn.version()
    info["name"] = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    info["compute_capability"] = f"{cc[0]}.{cc[1]}"
    free, total = torch.cuda.mem_get_info(0)
    info["free_vram_gb"] = round(free / GB, 2)
    info["total_vram_gb"] = round(total / GB, 2)
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        drv = pynvml.nvmlSystemGetDriverVersion()
        info["driver"] = drv.decode() if isinstance(drv, bytes) else str(drv)
        cv = int(pynvml.nvmlSystemGetCudaDriverVersion())
        info["cuda_driver"] = f"{cv // 1000}.{(cv % 1000) // 10}"
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        info["nvml_free_vram_gb"] = round(mem.free / GB, 2)
        info["temperature_c"] = float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
    except Exception as exc:  # noqa: BLE001 - NVML is optional
        info["nvml_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _timed_steps(step: Callable[[], None], seconds: float, batch: int, warmup: int = 3) -> dict[str, float]:
    import torch

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    n, t0 = 0, time.perf_counter()
    while True:
        step()
        n += 1
        if n % 2 == 0:
            torch.cuda.synchronize()
            if time.perf_counter() - t0 >= seconds:
                break
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"steps": n, "seconds": round(dt, 2), "img_per_s": round(n * batch / dt, 1)}


def speed_test(profile: dict[str, Any], seconds: float = 60.0) -> dict[str, Any]:
    """Synthetic AMP training throughput of SeverityNet and the vessel U-Net at the profile settings.

    Raises ``torch.cuda.OutOfMemoryError`` if the profile batch does not fit.
    """
    import torch

    from ropnet.losses.seg import dice_bce_loss
    from ropnet.models.severity import SeverityNet
    from ropnet.models.unet import build_unet

    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    out: dict[str, Any] = {"amp": "fp16 + GradScaler", "memory_format": "contiguous NCHW",
                           "seconds_budget": float(seconds)}
    sev = profile["severity"]
    model = SeverityNet("efficientnet_b3", pretrained=False, grad_ckpt=bool(sev.get("grad_ckpt"))).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    x = torch.randn(int(sev["batch"]), 3, int(sev["size"]), int(sev["size"]), device=dev)
    soft = torch.tensor([[0.2, 0.3, 0.5]], device=dev).repeat(x.shape[0], 1)

    def sev_step() -> None:
        from ropnet.losses.corn_soft import corn_soft_loss

        with torch.autocast("cuda", dtype=torch.float16):
            o = model(x)
            loss = corn_soft_loss(o["plus_logits"].float(), soft) + o["rop_logit"].float().mean() * 0.0
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    s = _timed_steps(sev_step, seconds * 0.6, x.shape[0])
    s.update({"size": int(sev["size"]), "batch": int(sev["batch"]),
              "peak_mem_gb": round(torch.cuda.max_memory_allocated() / GB, 2)})
    out["severity"] = s
    model = opt = x = None  # free GPU memory; rebinding (not del) keeps sev_step's names defined
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    un = profile["unet"]
    crop = max(32, int(int(un["size"]) * UNET_CROP_FRAC) // 32 * 32)
    net = build_unet("efficientnet-b3", in_channels=4, encoder_weights=None).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    xu = torch.randn(int(un["batch"]), 4, crop, crop, device=dev)
    yu = (torch.rand(int(un["batch"]), 1, crop, crop, device=dev) > 0.9).float()

    def unet_step() -> None:
        with torch.autocast("cuda", dtype=torch.float16):
            loss = dice_bce_loss(net(xu).float(), yu)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    u = _timed_steps(unet_step, seconds * 0.4, xu.shape[0])
    u.update({"crop": crop, "batch": int(un["batch"]),
              "peak_mem_gb": round(torch.cuda.max_memory_allocated() / GB, 2)})
    out["unet"] = u
    net = opt = xu = yu = None  # free GPU memory; rebinding (not del) keeps unet_step's names defined
    torch.cuda.empty_cache()
    for key in ("severity", "unet"):
        ips = out[key]["img_per_s"]
        out[key]["est_sec_per_epoch"] = {str(n): round(n / ips, 1) for n in (2000, 8000)}
    return out


def build_profile_doc(name: str, info: dict[str, Any], device: str) -> dict[str, Any]:
    doc: dict[str, Any] = {"profile": name, "device": device}
    doc.update(copy.deepcopy(PROFILES[name]))
    doc["amp"] = {"dtype": "fp16", "channels_last": False,
                  "note": "channels_last + fp16 is ~5x slower for EfficientNet on this GPU (INTERFACES section 0)"}
    doc["thermal"] = {"limit_c": 87, "poll_s": 30}
    doc["selection"] = {"rule": "free VRAM (B12)", "thresholds_gb": THRESHOLDS_GB,
                        "free_vram_gb": info.get("free_vram_gb")}
    doc["gpu"] = {k: info.get(k) for k in ("name", "total_vram_gb", "free_vram_gb", "driver", "cuda_driver",
                                           "cuda_runtime", "cudnn", "torch", "compute_capability")}
    doc["table"] = copy.deepcopy(PROFILES)
    doc["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return doc


def write_profile(doc: dict[str, Any], out: Path) -> None:
    """Write the profile YAML atomically (plain types only: version objects become strings)."""
    plain = json.loads(json.dumps(doc, default=str))
    text = ("# Written by scripts/check_gpu.py (CLAUDE.md B12). Re-run it after a driver / hardware change.\n"
            + yaml.safe_dump(plain, sort_keys=False))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Check the GPU, choose a training profile and run a speed test.")
    p.add_argument("--allow-cpu", action="store_true", help="write a CPU (small) profile instead of failing")
    p.add_argument("--seconds", type=float, default=60.0, help="speed-test budget in seconds (default 60)")
    p.add_argument("--no-speed-test", action="store_true")
    p.add_argument("--profile", choices=ORDER, default=None, help="force a profile (skip the VRAM rule)")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="output YAML (default configs/gpu_profile.yaml)")
    args = p.parse_args(argv)
    out = Path(args.out)
    info = gpu_info()
    print(f"torch {info['torch']} (CUDA runtime {info['cuda_runtime']})")
    if not info["cuda_available"]:
        msg = ("CUDA is not available: install the NVIDIA driver and a CUDA build of PyTorch (manual step H6), "
               "then re-run scripts/check_gpu.py.")
        if not args.allow_cpu:
            print(f"ERROR: {msg} Use --allow-cpu to write a CPU profile anyway.", file=sys.stderr)
            return 1
        print(f"WARNING: {msg} Writing the small profile with device: cpu (--allow-cpu).")
        doc = build_profile_doc(args.profile or "small", info, "cpu")
        doc["speed_test"] = {"skipped": "no CUDA"}
        write_profile(doc, out)
        print(f"wrote {out}")
        return 0
    print(f"GPU: {info['name']} (compute capability {info['compute_capability']})")
    print(f"VRAM: total {info['total_vram_gb']} GB, free {info['free_vram_gb']} GB")
    print(f"driver {info['driver']} (supports CUDA {info['cuda_driver']}), cuDNN {info['cudnn']}, "
          f"GPU temperature {info['temperature_c']} C")
    name = args.profile or choose_profile(float(info["free_vram_gb"]))
    print(f"profile: {name} (free VRAM rule: small < 6 GB, medium 6 to < 8 GB, large >= 8 GB)")
    doc = build_profile_doc(name, info, "cuda")
    if args.no_speed_test:
        doc["speed_test"] = {"skipped": "--no-speed-test"}
    else:
        import torch

        downgraded: list[str] = []
        while True:
            try:
                print(f"speed test (~{args.seconds:.0f} s) at the {name} profile ...")
                st = speed_test(PROFILES[name], args.seconds)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                i = ORDER.index(name)
                if i == 0:
                    print("ERROR: out of memory even at the small profile", file=sys.stderr)
                    st = {"error": "out of memory at the small profile"}
                    break
                downgraded.append(name)
                name = ORDER[i - 1]
                print(f"out of memory: falling back to the {name} profile")
        if downgraded:
            doc = build_profile_doc(name, info, "cuda")
            doc["selection"]["downgraded_from"] = downgraded
        doc["speed_test"] = st
        if "severity" in st:
            for key, label in (("severity", f"SeverityNet effb3 {st['severity']['size']} px"),
                               ("unet", f"U-Net effb3 {st['unet']['crop']} px crops")):
                r = st[key]
                e = r["est_sec_per_epoch"]
                print(f"  {label}, batch {r['batch']}: {r['img_per_s']} img/s, peak {r['peak_mem_gb']} GB -> "
                      f"~{e['2000'] / 60:.1f} min / epoch of 2,000 images, ~{e['8000'] / 60:.1f} min / 8,000")
    write_profile(doc, out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "ml"))
    sys.exit(main())

#!/usr/bin/env python3
"""Native, cross-platform task runner for the ROP screening project (CLAUDE.md B11).

Every ``make <target>`` delegates to this file, so ``python scripts/run.py <target>`` is the exact
equivalent on machines without GNU make (Windows-first). It uses the Python standard library only,
because ``setup`` has to run *before* the virtual environment exists.

Targets
-------
B11:    setup, gpu-check, data, train, eval, export, serve, e2e, demo
extras: test, lint, clean, status, human-steps

Global flags (before or after the target name)::

    --dry-run        print every command that would run, execute nothing
    --python PATH    interpreter for project scripts (default: .venv, or $ROP_PYTHON)

Arguments that a target does not know are forwarded to the underlying script for
gpu-check / data (download_data.py) / train / eval / export / test (pytest) / e2e (Playwright)
/ human-steps, e.g. ``python scripts/run.py train --only severity``.

``serve`` uses Docker Compose when Docker is installed, otherwise the NATIVE mode of
docs/INTERFACES.md section 8: embedded PostgreSQL (:5433), ML service (:8000), API (:4000) and
web app (:5173), with health checks, prefixed log streaming and clean shutdown on Ctrl+C.
``serve --background`` detaches (pid file ``data/run/stack.json``, logs ``data/run/logs/``) and
``serve --stop`` stops a background stack.

Screening support only. Not a diagnosis.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IS_WINDOWS = os.name == "nt"
DISCLAIMER = "Screening support only. Not a diagnosis."

#: Targets listed in CLAUDE.md B11 (order preserved) and the developer extras.
B11_TARGETS: tuple[str, ...] = ("setup", "gpu-check", "data", "train", "eval", "export", "serve", "e2e", "demo")
EXTRA_TARGETS: tuple[str, ...] = ("test", "lint", "clean", "status")

TORCH_INDEX_CUDA = "https://download.pytorch.org/whl/cu128"
TORCH_INDEX_CPU = "https://download.pytorch.org/whl/cpu"
MIN_TORCH_CUDA = (12, 8)  # RTX 50-series (sm_120) needs CUDA 12.8 wheels or newer

#: Data pipeline (B11 `make data`), run in this order. Scripts are owned by integration (INTERFACES §8).
DATA_PIPELINE: tuple[str, ...] = (
    "scripts/download_data.py",
    "scripts/inspect_datasets.py",
    "scripts/build_manifest.py",
    "scripts/preprocess_cache.py",
)
EXPORT_PIPELINE: tuple[str, ...] = ("scripts/export_onnx.py", "scripts/make_model_card.py")

WEB_URL = "http://localhost:5173"
#: Native stack environment (docs/INTERFACES.md section 8).
DATABASE_URL = "postgresql://rop:rop@localhost:5433/rop"
ML_URL = "http://127.0.0.1:8000"  # not localhost: Windows tries IPv6 first (~2 s/request)
COMPOSE_FILE_REL = "infra/docker-compose.yml"

# Windows process-creation flags (subprocess exposes some of them only on Windows builds).
WIN_CREATE_NEW_PROCESS_GROUP = 0x00000200
WIN_CREATE_NO_WINDOW = 0x08000000
WIN_CREATE_BREAKAWAY_FROM_JOB = 0x01000000


# --------------------------------------------------------------------------------------------
# Paths (functions, so tests can point ROOT at a temporary directory)
# --------------------------------------------------------------------------------------------
def run_dir() -> Path:
    return ROOT / "data" / "run"


def log_dir() -> Path:
    return run_dir() / "logs"


def pid_file() -> Path:
    return run_dir() / "stack.json"


def venv_python() -> Path:
    return ROOT / ".venv" / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")


def rel(path: str | os.PathLike[str]) -> str:
    """Path relative to the repo root with forward slashes when possible (for display/argv)."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix() or "."
    except (ValueError, OSError):
        return str(p)


# --------------------------------------------------------------------------------------------
# Errors, context and commands
# --------------------------------------------------------------------------------------------
class TaskError(RuntimeError):
    """A task failed; ``code`` becomes the process exit status."""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code if code else 1


@dataclass
class Ctx:
    """Per-invocation settings shared by all tasks."""

    dry_run: bool = False
    python: str | None = None

    def say(self, msg: str) -> None:
        print(f"==> {msg}", flush=True)

    def note(self, msg: str) -> None:
        print(f"    {msg}", flush=True)

    def warn(self, msg: str) -> None:
        print(f"WARNING: {msg}", flush=True)

    def echo(self, cmd: Cmd, suffix: str = "") -> None:
        print(f"{'[dry-run] ' if self.dry_run else ''}$ {cmd.display()}{suffix}", flush=True)


def _display_arg(arg: str) -> str:
    if os.path.isabs(arg):
        shown = rel(arg)
        return shown
    return arg


def fmt_cmd(argv: Sequence[str]) -> str:
    """Shell-quoted, human-readable command line (paths under the repo shown relative)."""
    parts = [_display_arg(str(a)) for a in argv]
    return subprocess.list2cmdline(parts) if IS_WINDOWS else shlex.join(parts)


@dataclass
class Cmd:
    """A command: real ``argv`` plus what to show the user (``shown``) and extra environment."""

    argv: list[str]
    cwd: Path = field(default_factory=lambda: ROOT)
    env: dict[str, str] | None = None
    shown: list[str] | None = None
    show_env: tuple[str, ...] = ()

    def display(self) -> str:
        prefix = ""
        if Path(self.cwd).resolve() != ROOT.resolve():
            prefix = f"(cd {rel(self.cwd)}) "
        env_txt = "".join(f"{k}={(self.env or {}).get(k, '')} " for k in self.show_env)
        return prefix + env_txt + fmt_cmd(self.shown or self.argv)


def base_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUNBUFFERED", "1")  # live, prefixed log streaming of Python services
    env.setdefault("ROP_ROOT", str(ROOT))
    if extra:
        env.update(extra)
    return env


def run(ctx: Ctx, cmd: Cmd, check: bool = True) -> int:
    """Print and run a blocking command. Returns its exit code (raises TaskError when check fails)."""
    ctx.echo(cmd)
    if ctx.dry_run:
        return 0
    try:
        proc = subprocess.Popen(cmd.argv, cwd=str(cmd.cwd), env=base_env(cmd.env))
    except FileNotFoundError as exc:
        raise TaskError(f"command not found: {cmd.argv[0]} ({exc})", 127) from exc
    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        # The child shares our console and received Ctrl+C as well: give it time to exit cleanly.
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            kill_tree(proc.pid, popen=proc, graceful=False)
        raise TaskError("interrupted by user", 130) from None
    if check and rc != 0:
        raise TaskError(f"command failed (exit code {rc}): {cmd.display()}", rc)
    return rc


def project_python(ctx: Ctx) -> str:
    """Interpreter for project scripts: --python, $ROP_PYTHON, then .venv."""
    if ctx.python:
        return ctx.python
    if os.environ.get("ROP_PYTHON"):
        return os.environ["ROP_PYTHON"]
    vp = venv_python()
    if vp.exists() or ctx.dry_run:
        return str(vp)
    raise TaskError(
        "virtual environment not found at .venv - run `python scripts/run.py setup` first "
        "(or pass --python PATH / set ROP_PYTHON)"
    )


def py_cmd(ctx: Ctx, *args: str, env: dict[str, str] | None = None) -> Cmd:
    return Cmd([project_python(ctx), *args], env=env)


def require_scripts(ctx: Ctx, scripts: Iterable[str]) -> None:
    """Fail early (before hours of work) when an entry-point script is missing."""
    missing = [s for s in scripts if not (ROOT / s).is_file()]
    if not missing:
        return
    msg = (
        f"missing entry-point script(s): {', '.join(missing)}. They are written by the integration step "
        "(docs/INTERFACES.md section 8)."
    )
    if ctx.dry_run:
        ctx.warn(msg + " (dry-run: continuing)")
        return
    raise TaskError(msg)


def find_uv() -> str | None:
    return shutil.which("uv")


def npm_argv(tool: str = "npm") -> list[str]:
    """argv prefix for npm/npx.

    On Windows ``node <npm-cli.js>`` avoids the cmd.exe wrapper (argument mangling, "Terminate batch
    job?" prompts). Like Node's own ``npm.cmd`` shim, an npm installed into the global prefix
    (``npm i -g npm``; default ``%APPDATA%\\npm``) wins over the copy bundled with Node.
    """
    if IS_WINDOWS:
        node = shutil.which("node")
        if node:
            dirs: list[Path] = []
            prefix = os.environ.get("NPM_CONFIG_PREFIX") or os.environ.get("npm_config_prefix")
            if prefix:
                dirs.append(Path(prefix))
            if os.environ.get("APPDATA"):
                dirs.append(Path(os.environ["APPDATA"]) / "npm")
            dirs.append(Path(node).parent)
            for base in dirs:
                cli = base / "node_modules" / "npm" / "bin" / f"{tool}-cli.js"
                if cli.is_file():
                    return [node, str(cli)]
        return [shutil.which(f"{tool}.cmd") or shutil.which(tool) or f"{tool}.cmd"]
    return [shutil.which(tool) or tool]


def npm(*args: str, cwd: Path | None = None, env: dict[str, str] | None = None,
        show_env: tuple[str, ...] = ()) -> Cmd:
    return Cmd(npm_argv("npm") + list(args), cwd=cwd or ROOT, env=env, shown=["npm", *args], show_env=show_env)


def npx(*args: str, cwd: Path | None = None, env: dict[str, str] | None = None) -> Cmd:
    return Cmd(npm_argv("npx") + list(args), cwd=cwd or ROOT, env=env, shown=["npx", *args])


def require_node(ctx: Ctx) -> None:
    if ctx.dry_run:
        return
    node = shutil.which("node")
    if not node:
        raise TaskError("Node.js not found on PATH - install Node.js 22 LTS from https://nodejs.org")
    try:
        out = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
        major = int(out.lstrip("v").split(".")[0])
    except (OSError, ValueError, subprocess.SubprocessError):
        return
    if major < 18:
        raise TaskError(f"Node.js {out} is too old - Node.js 22 LTS is required")


def has_package(pkg: str) -> bool:
    return (ROOT / pkg / "package.json").is_file()


def has_nvidia_gpu() -> bool:
    """True when `nvidia-smi -L` lists at least one GPU."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        res = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0 and "GPU" in res.stdout


def docker_available() -> bool:
    exe = shutil.which("docker")
    if not exe:
        return False
    try:
        res = subprocess.run([exe, "compose", "version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0


def compose(ctx: Ctx, *args: str) -> Cmd:
    """`docker compose -f infra/docker-compose.yml ...` with JWT_SECRET set (the compose file requires it)."""
    exe = shutil.which("docker") or "docker"
    base = ["compose", "-f", COMPOSE_FILE_REL]
    return Cmd([exe, *base, *args], shown=["docker", *base, *args], env={"JWT_SECRET": jwt_secret(ctx)})


def jwt_secret(ctx: Ctx) -> str:
    """$JWT_SECRET, else a per-machine dev secret persisted in data/run/jwt_secret (gitignored)."""
    if os.environ.get("JWT_SECRET"):
        return os.environ["JWT_SECRET"]
    path = run_dir() / "jwt_secret"
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    if ctx.dry_run:
        return "<generated-dev-secret>"
    path.parent.mkdir(parents=True, exist_ok=True)
    value = secrets.token_urlsafe(48)
    path.write_text(value, encoding="utf-8")
    return value


def stack_env(ctx: Ctx) -> dict[str, str]:
    """Environment shared by the native API / DB / seed commands (docs/INTERFACES.md section 8)."""
    return {
        "DATABASE_URL": DATABASE_URL,
        "ML_URL": ML_URL,
        "JWT_SECRET": jwt_secret(ctx),
        "STORAGE_DIR": str(ROOT / "data" / "uploads"),
        "PORT": "4000",
    }


# --------------------------------------------------------------------------------------------
# Process utilities (Windows process trees, POSIX process groups)
# --------------------------------------------------------------------------------------------
def _kernel32():  # pragma: no cover - Windows only
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    k32.GetProcessTimes.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    return k32


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_ERROR_ACCESS_DENIED = 5


def pid_alive(pid: int) -> bool:
    """True if a process with this pid is running (zombies count as dead)."""
    if pid <= 0:
        return False
    if IS_WINDOWS:  # pragma: no cover - platform specific
        import ctypes
        from ctypes import wintypes

        k32 = _kernel32()
        handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == _STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def process_start_time(pid: int) -> float | None:
    """Opaque process creation timestamp (guards against pid reuse), None if unknown."""
    if IS_WINDOWS:  # pragma: no cover - platform specific
        import ctypes
        from ctypes import wintypes

        k32 = _kernel32()
        handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return None
        try:
            times = [wintypes.FILETIME() for _ in range(4)]
            if not k32.GetProcessTimes(handle, *[ctypes.byref(t) for t in times]):
                return None
            created = times[0]
            return float((created.dwHighDateTime << 32) | created.dwLowDateTime)
        finally:
            k32.CloseHandle(handle)
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
            return float(fh.read().rsplit(")", 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


def _windows_process_table() -> dict[int, int]:  # pragma: no cover - Windows only
    """{pid: parent_pid} for every process (Toolhelp32 snapshot)."""
    import ctypes
    from ctypes import wintypes

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260),
        ]

    k32 = _kernel32()
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if not snap or snap == wintypes.HANDLE(-1).value:
        return {}
    table: dict[int, int] = {}
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            table[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return table


def descendants(pid: int) -> list[int]:
    """All descendant pids (Windows only; POSIX uses process groups instead)."""
    if not IS_WINDOWS:
        return []
    table = _windows_process_table()
    children: dict[int, list[int]] = {}
    for child, parent in table.items():
        children.setdefault(parent, []).append(child)
    out: list[int] = []
    stack = [pid]
    root_start = process_start_time(pid)
    while stack:
        cur = stack.pop()
        for child in children.get(cur, []):
            if child in out or child == pid:
                continue
            start = process_start_time(child)
            # A recycled parent pid would make an unrelated older process look like a child.
            if root_start is not None and start is not None and start < root_start:
                continue
            out.append(child)
            stack.append(child)
    return out


def _wait_dead(pid: int, timeout: float, popen: subprocess.Popen | None = None) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if popen is not None:
            if popen.poll() is not None:
                return True
        elif not pid_alive(pid):
            return True
        time.sleep(0.2)
    return popen.poll() is not None if popen is not None else not pid_alive(pid)


def kill_tree(pid: int, popen: subprocess.Popen | None = None, graceful: bool = True, timeout: float = 5.0) -> None:
    """Terminate a process and all of its descendants.

    Windows: optional CTRL_BREAK to the process group (same console only), then
    ``taskkill /T /F`` plus a sweep of descendants captured beforehand.
    POSIX: SIGTERM to the process group (``start_new_session``), then SIGKILL.
    """
    alive = (popen.poll() is None) if popen is not None else pid_alive(pid)
    if not alive:
        return
    if IS_WINDOWS:  # pragma: no cover - platform specific
        tree = descendants(pid)
        if graceful:
            try:
                os.kill(pid, signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
            except OSError:
                pass
            _wait_dead(pid, timeout, popen)
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, timeout=60)
        for child in tree:
            if pid_alive(child):
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(child)], capture_output=True, timeout=60)
        _wait_dead(pid, timeout, popen)
        return
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return
    own_group = pgid == os.getpgid(0)

    def _signal(sig: int) -> None:
        try:
            if own_group:
                os.kill(pid, sig)
            else:
                os.killpg(pgid, sig)
        except ProcessLookupError:
            pass

    _signal(signal.SIGTERM if graceful else signal.SIGKILL)
    if not _wait_dead(pid, timeout, popen):
        _signal(signal.SIGKILL)
        _wait_dead(pid, timeout, popen)
    elif not own_group:
        try:  # stray group members that ignored SIGTERM
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def spawn(cmd: Cmd, background: bool, log_path: Path) -> subprocess.Popen:
    """Start a long-running service in its own process group / session.

    Foreground: stdout+stderr are piped (streamed with a prefix by LogMux).
    Background: output goes to ``log_path``; the process survives this script.
    """
    kwargs: dict = {"cwd": str(cmd.cwd), "env": base_env(cmd.env), "stdin": subprocess.DEVNULL}
    log_fh = None
    if background:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "ab")  # noqa: SIM115 - handed to the child
        kwargs.update(stdout=log_fh, stderr=subprocess.STDOUT)
    else:
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        if IS_WINDOWS:
            flags = WIN_CREATE_NEW_PROCESS_GROUP | (WIN_CREATE_NO_WINDOW if background else 0)
            if background:
                try:
                    return subprocess.Popen(cmd.argv, creationflags=flags | WIN_CREATE_BREAKAWAY_FROM_JOB, **kwargs)
                except OSError:
                    pass  # job does not allow breakaway
            return subprocess.Popen(cmd.argv, creationflags=flags, **kwargs)
        return subprocess.Popen(cmd.argv, start_new_session=True, **kwargs)
    except FileNotFoundError as exc:
        raise TaskError(f"command not found: {cmd.argv[0]} ({exc})", 127) from exc
    finally:
        if log_fh is not None:
            log_fh.close()


def port_open(port: int, timeout: float = 0.5) -> bool:
    for host in ("127.0.0.1", "::1"):
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def http_status(url: str, timeout: float = 3.0) -> int | None:
    """HTTP status code of a GET (4xx/5xx included), None if nothing answers."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=timeout) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except (urllib.error.URLError, OSError, ValueError):
        return None


@dataclass(frozen=True)
class Service:
    name: str
    port: int
    health_url: str | None  # None: TCP port check only
    timeout: float
    label: str


SERVICES: tuple[Service, ...] = (
    Service("db", 5433, None, 180.0, "PostgreSQL"),
    Service("ml", 8000, ML_URL + "/health", 240.0, "ML service"),
    Service("api", 4000, "http://localhost:4000/api/health", 120.0, "API"),
    Service("web", 5173, WEB_URL + "/", 90.0, "Web app"),
)
SERVICE_BY_NAME = {s.name: s for s in SERVICES}


def service_up(svc: Service) -> bool:
    """Port open and (for HTTP services) the health URL answers below 500.

    The cheap TCP probe comes first: on Windows a refused localhost connection takes about 2 s per
    address family, so probing HTTP on a closed port would be several times slower.
    """
    if not port_open(svc.port):
        return False
    if svc.health_url:
        code = http_status(svc.health_url)
        return code is not None and code < 500
    return True


def tail(path: Path, lines: int = 25) -> str:
    try:
        data = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(data[-lines:])


def wait_for(ctx: Ctx, svc: Service, proc: subprocess.Popen, timeout: float, log_path: Path) -> None:
    ctx.note(f"waiting for {svc.label} on port {svc.port} (timeout {int(timeout)} s) ...")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if service_up(svc):
            ctx.note(f"{svc.label} is up")
            return
        if proc.poll() is not None:
            raise TaskError(
                f"{svc.label} exited with code {proc.returncode} before becoming healthy. Last log lines:\n"
                f"{tail(log_path)}"
            )
        time.sleep(1.0)
    raise TaskError(f"{svc.label} did not become healthy within {int(timeout)} s (see {rel(log_path)})")


class LogMux:
    """Streams each foreground service's output with a coloured ``[name]`` prefix and tees to a log file."""

    COLORS = {"db": "35", "ml": "36", "api": "33", "web": "32"}

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
        if self.color and IS_WINDOWS:  # pragma: no cover - enable ANSI escapes in the Windows console
            try:
                import ctypes

                k32 = ctypes.windll.kernel32
                handle = k32.GetStdHandle(-11)
                mode = ctypes.c_uint32()
                if k32.GetConsoleMode(handle, ctypes.byref(mode)):
                    k32.SetConsoleMode(handle, mode.value | 0x0004)
            except (OSError, AttributeError):
                self.color = False

    def attach(self, name: str, proc: subprocess.Popen, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        thread = threading.Thread(target=self._pump, args=(name, proc, log_path), daemon=True)
        thread.start()

    def _pump(self, name: str, proc: subprocess.Popen, log_path: Path) -> None:
        prefix = f"[{name:>3}]"
        if self.color:
            prefix = f"\x1b[{self.COLORS.get(name, '37')}m{prefix}\x1b[0m"
        assert proc.stdout is not None
        with open(log_path, "a", encoding="utf-8") as fh:
            for raw in iter(proc.stdout.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                with self.lock:
                    print(f"{prefix} {line}", flush=True)
                    fh.write(line + "\n")
                    fh.flush()


# --------------------------------------------------------------------------------------------
# Background stack state (data/run/stack.json)
# --------------------------------------------------------------------------------------------
def load_state() -> dict | None:
    try:
        return json.loads(pid_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_state(state: dict) -> None:
    pid_file().parent.mkdir(parents=True, exist_ok=True)
    tmp = pid_file().with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, pid_file())


def clear_state() -> None:
    try:
        pid_file().unlink()
    except FileNotFoundError:
        pass


def state_alive(state: dict | None) -> list[str]:
    """Names of services in the pid file whose processes are still running (pid-reuse safe)."""
    if not state or state.get("mode") != "native":
        return []
    alive = []
    for name, info in state.get("services", {}).items():
        pid = int(info.get("pid", 0))
        if pid_alive(pid):
            recorded, now = info.get("start_time"), process_start_time(pid)
            if recorded is None or now is None or abs(float(recorded) - now) < 1e-6:
                alive.append(name)
    return alive


# --------------------------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------------------------
def cpu_requirement_line(line: str) -> str:
    """Map one requirements line to its CPU equivalent.

    ``onnxruntime-gpu>=1.20 ; platform_system != "Darwin"`` becomes ``onnxruntime>=1.20`` (the CPU
    wheel exists for every platform, so the environment marker is dropped); other lines are unchanged.
    """
    stripped = line.strip()
    if not stripped.startswith("onnxruntime-gpu"):
        return line
    spec = stripped.split(";", 1)[0].split("#", 1)[0].strip()
    return "onnxruntime" + spec[len("onnxruntime-gpu"):]


def write_cpu_requirements(src: Path, dst: Path) -> Path:
    """Copy requirements, swapping the CUDA ONNX Runtime for the CPU build (no NVIDIA GPU / CI / Docker)."""
    out_lines = [cpu_requirement_line(line) for line in src.read_text(encoding="utf-8").splitlines()]
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return dst


def torch_matches(python: str, want_cuda: bool) -> bool:
    """True when torch is importable in `python` and (if wanted) built for CUDA >= 12.8."""
    code = "import torch; print(torch.__version__); print(torch.version.cuda or '')"
    try:
        res = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return False
    if res.returncode != 0:
        return False
    lines = res.stdout.strip().splitlines()
    cuda = lines[1].strip() if len(lines) > 1 else ""
    if not want_cuda:
        return True
    try:
        major, minor = (int(x) for x in cuda.split(".")[:2])
    except ValueError:
        return False
    return (major, minor) >= MIN_TORCH_CUDA


def task_setup(ctx: Ctx, args: argparse.Namespace, extra: list[str]) -> None:
    if not args.skip_python:
        _setup_python(ctx, args)
    if not args.skip_node:
        _setup_node(ctx)
    ctx.say("setup complete. Next: `python scripts/run.py gpu-check`, then `python scripts/check_human_steps.py`.")


def _setup_python(ctx: Ctx, args: argparse.Namespace) -> None:
    ctx.say("Python environment (.venv)")
    if sys.version_info < (3, 10):
        raise TaskError(f"Python >= 3.10 is required to bootstrap (found {sys.version.split()[0]}); 3.11 recommended")
    uv = find_uv()
    vp = venv_python()
    vp_rel = rel(vp)
    if vp.exists():
        ctx.note(".venv already exists - reusing it")
    elif uv:
        run(ctx, Cmd([uv, "venv", ".venv", "--python", "3.11"], shown=["uv", "venv", ".venv", "--python", "3.11"]))
    else:
        ctx.note("uv not found - using the standard venv module")
        run(ctx, Cmd([sys.executable, "-m", "venv", ".venv"], shown=["python", "-m", "venv", ".venv"]))

    def pip(*pkgs: str) -> Cmd:
        if uv:
            args = ["pip", "install", "--python", vp_rel, *pkgs]
            return Cmd([uv, *args], shown=["uv", *args])
        return Cmd([str(vp), "-m", "pip", "install", *pkgs])

    if not uv:
        run(ctx, Cmd([str(vp), "-m", "pip", "install", "--upgrade", "pip"]))

    gpu = (not args.cpu) and has_nvidia_gpu()
    index = TORCH_INDEX_CUDA if gpu else TORCH_INDEX_CPU
    ctx.note(f"NVIDIA GPU {'detected' if gpu else 'not detected (or --cpu)'} -> torch/torchvision from {index}")
    if not ctx.dry_run and not args.reinstall_torch and vp.exists() and torch_matches(str(vp), gpu):
        ctx.note("a matching torch build is already installed - skipping (use --reinstall-torch to force)")
    else:
        if ctx.dry_run:
            ctx.note("(at run time this is skipped when a matching torch build is already installed)")
        run(ctx, pip("torch", "torchvision", "--index-url", index))

    req = ROOT / "ml" / "requirements.txt"
    if not req.is_file() and not ctx.dry_run:
        raise TaskError("ml/requirements.txt not found")
    req_used = req
    if not gpu:
        req_used = run_dir() / "requirements-cpu.txt"
        ctx.note("no NVIDIA GPU: installing CPU onnxruntime instead of onnxruntime-gpu "
                 f"({rel(req_used)} generated from ml/requirements.txt)")
        if not ctx.dry_run:
            write_cpu_requirements(req, req_used)
    run(ctx, pip("-r", rel(req_used)))
    run(ctx, pip("-e", "ml"))


def _setup_node(ctx: Ctx) -> None:
    ctx.say("Node dependencies (api/, web/)")
    require_node(ctx)
    for pkg in ("api", "web"):
        if not has_package(pkg):
            ctx.warn(f"{pkg}/package.json not found - skipping {pkg} dependencies")
            continue
        pkg_dir = ROOT / pkg
        run(ctx, npm("ci" if (pkg_dir / "package-lock.json").is_file() else "install", cwd=pkg_dir))
    if has_package("api") and (ROOT / "api" / "prisma").is_dir():
        run(ctx, npx("prisma", "generate", cwd=ROOT / "api"))
    if has_package("web"):
        run(ctx, npx("playwright", "install", "chromium", cwd=ROOT / "web"))


def task_gpu_check(ctx: Ctx, args: argparse.Namespace, extra: list[str]) -> None:
    require_scripts(ctx, ["scripts/check_gpu.py"])
    ctx.note("verifies CUDA, prints GPU/VRAM/driver, writes configs/gpu_profile.yaml and runs a short speed test")
    run(ctx, py_cmd(ctx, "scripts/check_gpu.py", *extra))


def task_data(ctx: Ctx, args: argparse.Namespace, extra: list[str]) -> None:
    steps = list(DATA_PIPELINE[1:] if args.skip_download else DATA_PIPELINE)
    require_scripts(ctx, steps)
    ctx.note("missing datasets are skipped and logged (CLAUDE.md B0.5); see data/DATASETS_FOUND.md afterwards")
    for i, script in enumerate(steps, 1):
        ctx.say(f"data step {i}/{len(steps)}: {script}")
        fwd = extra if script == "scripts/download_data.py" else []
        run(ctx, py_cmd(ctx, script, *fwd))


def task_train(ctx: Ctx, args: argparse.Namespace, extra: list[str]) -> None:
    require_scripts(ctx, ["scripts/train_all.py"])
    ctx.note("trains one model at a time on the local GPU (order: CLAUDE.md B12); checkpoints every epoch")
    resume = [] if args.no_resume else ["--resume"]
    run(ctx, py_cmd(ctx, "scripts/train_all.py", *resume, *extra))


def task_eval(ctx: Ctx, args: argparse.Namespace, extra: list[str]) -> None:
    require_scripts(ctx, ["scripts/eval_all.py"])
    ctx.note("LODO, soft-label ablation, explainability, adult-data study, safety -> reports/*.md")
    run(ctx, py_cmd(ctx, "scripts/eval_all.py", *extra))


def task_export(ctx: Ctx, args: argparse.Namespace, extra: list[str]) -> None:
    require_scripts(ctx, EXPORT_PIPELINE)
    ctx.say("export step 1/2: ONNX release bundle (models/release/)")
    run(ctx, py_cmd(ctx, EXPORT_PIPELINE[0], *extra))
    ctx.say("export step 2/2: model card (models/model_card.json + reports/model_card.md)")
    run(ctx, py_cmd(ctx, EXPORT_PIPELINE[1]))


@dataclass
class Step:
    kind: str  # "run" (blocking) or "spawn" (long-running service)
    cmd: Cmd
    service: Service | None = None


def native_plan(ctx: Ctx, build: bool = True) -> list[Step]:
    """Ordered native start-up plan (docs/INTERFACES.md section 8)."""
    env = stack_env(ctx)
    ml_env = {"ROP_ROOT": str(ROOT)}
    steps = [
        Step("spawn", npm("--prefix", "api", "run", "db:start", env=env), SERVICE_BY_NAME["db"]),
        Step("run", npm("--prefix", "api", "run", "db:migrate", env=env)),
        Step("spawn", Cmd([project_python(ctx), "-m", "uvicorn", "ropnet.serve.app:app", "--host", "127.0.0.1",
                           "--port", "8000"], env=ml_env), SERVICE_BY_NAME["ml"]),
    ]
    if build:
        steps.append(Step("run", npm("--prefix", "api", "run", "build", env=env)))
    steps.append(Step("spawn", npm("--prefix", "api", "run", "start", env=env), SERVICE_BY_NAME["api"]))
    if build:
        steps.append(Step("run", npm("--prefix", "web", "run", "build")))
    steps.append(Step("spawn", npm("--prefix", "web", "run", "preview"), SERVICE_BY_NAME["web"]))
    return steps


def print_urls(ctx: Ctx) -> None:
    ctx.say("stack URLs (once started):" if ctx.dry_run else "stack URLs:")
    ctx.note(f"Web app     {WEB_URL}")
    ctx.note("API         http://localhost:4000/api/health")
    ctx.note(f"ML service  {ML_URL}/health   (OpenAPI docs: {ML_URL}/docs)")
    ctx.note("PostgreSQL  localhost:5433 (database rop)")
    ctx.note(DISCLAIMER)


def _pg_ctl() -> Path | None:
    base = ROOT / "api" / "node_modules" / "@embedded-postgres"
    if not base.is_dir():
        return None
    for exe in ("pg_ctl.exe", "pg_ctl"):
        for cand in base.glob(f"*/native/bin/{exe}"):
            return cand
    return None


def graceful_db_stop(ctx: Ctx) -> None:
    """Fast-shutdown the embedded PostgreSQL with pg_ctl before killing its process tree (best effort)."""
    data_dir = ROOT / "data" / "pg"
    pg_ctl = _pg_ctl()
    if pg_ctl is None or not (data_dir / "postmaster.pid").is_file():
        return
    cmd = Cmd([str(pg_ctl), "stop", "-D", str(data_dir), "-m", "fast", "-w", "-t", "30"])
    ctx.echo(cmd)
    if ctx.dry_run:
        return
    try:
        subprocess.run(cmd.argv, capture_output=True, timeout=45)
    except (OSError, subprocess.SubprocessError):
        pass


def shutdown(ctx: Ctx, procs: list[tuple[Service, subprocess.Popen]], graceful: bool) -> None:
    for svc, proc in reversed(procs):
        if proc.poll() is not None:
            continue
        ctx.note(f"stopping {svc.label} (pid {proc.pid})")
        if svc.name == "db":
            graceful_db_stop(ctx)
        kill_tree(proc.pid, popen=proc, graceful=graceful)


def _preflight_native(ctx: Ctx) -> None:
    require_node(ctx)
    project_python(ctx)
    for pkg in ("api", "web"):
        if not has_package(pkg):
            raise TaskError(f"{pkg}/package.json not found - the {pkg} module is required for `serve`")
        if not (ROOT / pkg / "node_modules").is_dir():
            raise TaskError(f"{pkg}/node_modules missing - run `python scripts/run.py setup` first")
    if not (ROOT / "models" / "release" / "severity.onnx").is_file():
        ctx.note("models/release/severity.onnx not found -> the ML service runs in STUB mode "
                 "(responses carry model_version \"STUB\"; the UI shows the demo-mode banner)")


def _sigterm_as_interrupt(signum: int, frame: object) -> None:
    """POSIX: treat SIGTERM like Ctrl+C so the foreground stack shuts down cleanly."""
    raise KeyboardInterrupt


def serve_native(ctx: Ctx, background: bool, build: bool, timeout: float | None) -> None:
    ctx.say(f"serve: NATIVE mode ({'background' if background else 'foreground, Ctrl+C stops everything'})")
    if background and state_alive(load_state()):
        if not ctx.dry_run:
            raise TaskError("a background stack is already running (see `python scripts/run.py status`); "
                            "stop it with `python scripts/run.py serve --stop`")
        ctx.note("a background stack is already running - a real run would stop here "
                 "(stop it with `python scripts/run.py serve --stop`)")
    plan = native_plan(ctx, build=build)
    if ctx.dry_run:
        for step in plan:
            ctx.echo(step.cmd, "   &  (wait for health)" if step.kind == "spawn" else "")
        print_urls(ctx)
        return
    _preflight_native(ctx)
    procs: list[tuple[Service, subprocess.Popen]] = []
    mux = None if background else LogMux()
    state = {"mode": "native", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "services": {}}
    if not background and not IS_WINDOWS:
        signal.signal(signal.SIGTERM, _sigterm_as_interrupt)
    try:
        for step in plan:
            if step.kind == "run":
                run(ctx, step.cmd)
                continue
            svc = step.service
            assert svc is not None
            if service_up(svc):
                ctx.note(f"{svc.label} already answering on port {svc.port} - reusing it")
                continue
            if port_open(svc.port):
                raise TaskError(f"port {svc.port} ({svc.label}) is used by another program - free it and retry")
            log_path = log_dir() / f"{svc.name}.log"
            ctx.echo(step.cmd, "   &")
            proc = spawn(step.cmd, background=background, log_path=log_path)
            procs.append((svc, proc))
            if background:
                state["services"][svc.name] = {
                    "pid": proc.pid, "start_time": process_start_time(proc.pid), "port": svc.port,
                    "log": rel(log_path), "cmd": step.cmd.display(),
                }
                save_state(state)
            else:
                assert mux is not None
                mux.attach(svc.name, proc, log_path)
            wait_for(ctx, svc, proc, timeout or svc.timeout, log_path)
    except (TaskError, KeyboardInterrupt) as exc:
        ctx.warn("start-up failed - stopping the services started so far" if isinstance(exc, TaskError)
                 else "interrupted - stopping the services started so far")
        shutdown(ctx, procs, graceful=not background)
        if background:
            clear_state()
        if isinstance(exc, KeyboardInterrupt):
            raise TaskError("interrupted by user", 130) from None
        raise
    print_urls(ctx)
    if background:
        ctx.say(f"running in the background; logs in {rel(log_dir())}; stop with `python scripts/run.py serve --stop`")
        return
    ctx.say("streaming logs - press Ctrl+C to stop all services")
    try:
        while True:
            for svc, proc in procs:
                if proc.poll() is not None:
                    raise TaskError(f"{svc.label} exited unexpectedly with code {proc.returncode}")
            time.sleep(0.5)
    except KeyboardInterrupt:
        ctx.say("Ctrl+C received - shutting down")
    finally:
        shutdown(ctx, procs, graceful=True)
        ctx.say("all services stopped")


def serve_docker(ctx: Ctx, background: bool) -> None:
    ctx.say(f"serve: Docker Compose ({COMPOSE_FILE_REL})")
    if background:
        run(ctx, compose(ctx, "up", "--build", "-d", "--wait"))
        if not ctx.dry_run:
            save_state({"mode": "docker", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "services": {}})
        print_urls(ctx)
        ctx.say("stop with `python scripts/run.py serve --stop`")
        return
    print_urls(ctx)
    run(ctx, compose(ctx, "up", "--build"))


def serve_stop(ctx: Ctx) -> None:
    state = load_state()
    if not state:
        ctx.note(f"no background stack recorded in {rel(pid_file())} - nothing to stop")
        return
    if state.get("mode") == "docker":
        run(ctx, compose(ctx, "down"))
    else:
        services = state.get("services", {})
        for svc in reversed(SERVICES):
            info = services.get(svc.name)
            if not info:
                continue
            pid = int(info.get("pid", 0))
            if not pid_alive(pid):
                ctx.note(f"{svc.label}: not running (pid {pid})")
                continue
            recorded, now = info.get("start_time"), process_start_time(pid)
            if recorded is not None and now is not None and abs(float(recorded) - now) > 1e-6:
                ctx.warn(f"{svc.label}: pid {pid} now belongs to another process - not touching it")
                continue
            ctx.note(f"stopping {svc.label} (pid {pid})")
            if svc.name == "db":
                graceful_db_stop(ctx)
            if not ctx.dry_run:
                kill_tree(pid, graceful=False)
    if not ctx.dry_run:
        clear_state()
    ctx.say("background stack stopped")


def choose_docker(ctx: Ctx, args: argparse.Namespace) -> bool:
    if getattr(args, "native", False):
        return False
    if getattr(args, "docker", False):
        if not ctx.dry_run and not docker_available():
            raise TaskError("--docker requested but `docker compose` is not available")
        return True
    state = load_state()
    if state and state.get("mode") == "docker":
        return True
    if docker_available():
        return True
    ctx.note("Docker not found -> NATIVE mode (docs/INTERFACES.md section 8)")
    return False


def task_serve(ctx: Ctx, args: argparse.Namespace, extra: list[str]) -> None:
    if args.stop:
        serve_stop(ctx)
        return
    if choose_docker(ctx, args):
        serve_docker(ctx, background=args.background)
    else:
        serve_native(ctx, background=args.background, build=not args.no_build, timeout=args.timeout)


def stack_running(names: Sequence[str] = ("db", "ml", "api", "web")) -> bool:
    """True when every named service answers (probed in parallel)."""
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        return all(pool.map(service_up, [SERVICE_BY_NAME[n] for n in names]))


def task_e2e(ctx: Ctx, args: argparse.Namespace, extra: list[str]) -> None:
    started = False
    if not ctx.dry_run and not stack_running(("api", "web")):
        if not args.start:
            raise TaskError(f"the stack is not running ({WEB_URL} / :4000). Start it first with "
                            "`python scripts/run.py serve --background` (or pass --start)")
        serve_native(ctx, background=True, build=True, timeout=None)
        started = True
    elif ctx.dry_run and args.start:
        ctx.note("(--start: the stack would be started in the background first if it is not running)")
    try:
        fwd = ["--", *extra] if extra else []
        run(ctx, npm("--prefix", "web", "run", "e2e", *fwd, env={"E2E_BASE_URL": WEB_URL},
                     show_env=("E2E_BASE_URL",)))
    finally:
        if started:
            serve_stop(ctx)


def ml_mode(timeout: float = 5.0) -> str | None:
    """`mode` from the ML service's /health ("real" | "stub"); None when it does not answer."""
    try:
        with urllib.request.urlopen(ML_URL + "/health", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return None
    mode = data.get("mode") if isinstance(data, dict) else None
    return mode if isinstance(mode, str) else None


def has_npm_script(pkg: str, name: str) -> bool:
    """True when `<pkg>/package.json` defines the npm script `name`."""
    try:
        data = json.loads((ROOT / pkg / "package.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    scripts = data.get("scripts") if isinstance(data, dict) else None
    return isinstance(scripts, dict) and name in scripts


def task_demo(ctx: Ctx, args: argparse.Namespace, extra: list[str]) -> None:
    use_docker = choose_docker(ctx, args)
    started = False
    # Read-only probes, so a dry run takes the same branch as a real run.
    if not stack_running():
        ctx.note(f"stack not running - {'it would be started' if ctx.dry_run else 'starting it'} in the background")
        if use_docker:
            serve_docker(ctx, background=True)
        else:
            serve_native(ctx, background=True, build=True, timeout=None)
        started = not ctx.dry_run
    else:
        ctx.note("stack already running")
    demo_json = ROOT / "data" / "interim" / "demo_images.json"
    if not demo_json.is_file():
        if (ROOT / "scripts" / "seed_demo_images.py").is_file() or ctx.dry_run:
            ctx.say("selecting demo images (external-test images only) -> data/interim/demo_images.json")
            run(ctx, py_cmd(ctx, "scripts/seed_demo_images.py"))
        if not demo_json.is_file() and not ctx.dry_run:
            ctx.warn("data/interim/demo_images.json not found - db:seed will create demo users/patients "
                     "without demo screenings")
    if has_npm_script("api", "db:clean-test"):
        ctx.say("removing records left by tests (api db:clean-test)")
        if use_docker:
            run(ctx, compose(ctx, "exec", "-T", "api", "npm", "run", "db:clean-test"))
        else:
            run(ctx, npm("--prefix", "api", "run", "db:clean-test", env=stack_env(ctx)))
    else:
        ctx.note("api/package.json has no db:clean-test script - skipping test-data cleanup")
    mode = ml_mode()
    reset = mode == "real"
    if reset:
        ctx.note("ML service mode=real -> SEED_RESET_DEMO=1: demo screenings are regenerated from the current release")
    elif mode is None and ctx.dry_run:
        ctx.note("(SEED_RESET_DEMO=1 is passed to db:seed when the ML service reports mode=real)")
    else:
        ctx.note(f"ML service mode={mode or 'unknown'} -> existing demo screenings are kept")
    ctx.say("seeding demo data")
    if use_docker:
        run(ctx, compose(ctx, "exec", "-T", *(["-e", "SEED_RESET_DEMO=1"] if reset else []),
                         "api", "npm", "run", "db:seed"))
    else:
        env = {**stack_env(ctx), **({"SEED_RESET_DEMO": "1"} if reset else {})}
        run(ctx, npm("--prefix", "api", "run", "db:seed", env=env,
                     show_env=("SEED_RESET_DEMO",) if reset else ()))
    if args.no_browser:
        ctx.note(f"open {WEB_URL} in your browser")
    elif ctx.dry_run:
        ctx.note(f"[dry-run] would open {WEB_URL} in the default browser")
    else:
        ctx.note(f"opening {WEB_URL}")
        webbrowser.open(WEB_URL)
    ctx.note(DISCLAIMER)
    if started:
        ctx.note("the stack keeps running in the background; stop it with `python scripts/run.py serve --stop`")


def task_test(ctx: Ctx, args: argparse.Namespace, extra: list[str]) -> None:
    # `test python -- -k loss`: positionals that are not component names are pytest arguments.
    given = list(getattr(args, "components", []) or [])
    comps_given = [c for c in given if c in COMPONENTS]
    extra = [c for c in given if c not in COMPONENTS] + list(extra)
    components = comps_given or list(COMPONENTS)
    if extra and "python" not in components:
        raise TaskError(f"extra test arguments ({' '.join(extra)}) are only forwarded to pytest; "
                        "include the `python` component", 2)
    results: dict[str, str] = {}
    for comp in components:
        ctx.say(f"tests: {comp}")
        try:
            if comp == "python":
                run(ctx, py_cmd(ctx, "-m", "pytest", "ml/tests", "-q", *extra))
            elif not has_package(comp):
                results[comp] = f"SKIPPED ({comp}/package.json not found)"
                ctx.warn(results[comp])
                continue
            else:
                run(ctx, npm("--prefix", comp, "run", "test"))
            results[comp] = "PASS" if not ctx.dry_run else "DRY-RUN"
        except TaskError as exc:
            results[comp] = f"FAIL (exit {exc.code})"
    ctx.say("test summary: " + ", ".join(f"{k}={v}" for k, v in results.items()))
    failed = [k for k, v in results.items() if v.startswith("FAIL")]
    if failed:
        raise TaskError(f"tests failed: {', '.join(failed)}")


def _has_module(python: str, module: str) -> bool:
    try:
        res = subprocess.run([python, "-c", f"import {module}"], capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0


def task_lint(ctx: Ctx, args: argparse.Namespace, extra: list[str]) -> None:
    components = selected_components(args)
    failed: list[str] = []
    for comp in components:
        ctx.say(f"lint: {comp}")
        try:
            if comp == "python":
                py = project_python(ctx)
                if ctx.dry_run or _has_module(py, "ruff"):
                    if ctx.dry_run:
                        ctx.note("(falls back to a compileall syntax check when ruff is not installed)")
                    run(ctx, py_cmd(ctx, "-m", "ruff", "check", "ml", "scripts"))
                else:
                    ctx.note("ruff not installed in the venv - running a syntax check (compileall) instead; "
                             "`uv pip install ruff` enables full linting")
                    run(ctx, py_cmd(ctx, "-m", "compileall", "-q", "ml/ropnet", "ml/tests", "scripts"))
            elif not has_package(comp):
                ctx.warn(f"{comp}/package.json not found - skipped")
            else:
                run(ctx, npm("--prefix", comp, "run", "lint"))
        except TaskError:
            failed.append(comp)
    if failed:
        raise TaskError(f"lint failed: {', '.join(failed)}")


#: Never deleted by `clean`, whatever the flags (raw data, manifest, models, reports, specs).
PROTECTED = ("data/raw", "data/interim", "models", "reports", "configs", "references", "docs", ".git")


def clean_targets(cache: bool, everything: bool) -> list[Path]:
    paths = [ROOT / p for p in (
        "web/dist", "api/dist", "web/playwright-report", "web/test-results", "web/coverage", "api/coverage",
        "web/.lighthouseci", "data/run/logs", ".pytest_cache", "ml/.pytest_cache",
    )]
    for top in ("ml", "scripts"):
        base = ROOT / top
        if base.is_dir():
            for dirpath, dirnames, _ in os.walk(base):
                dirnames[:] = [d for d in dirnames if d not in ("node_modules", ".venv")]
                if Path(dirpath).name == "__pycache__":
                    paths.append(Path(dirpath))
                    dirnames[:] = []
    if cache or everything:
        paths.append(ROOT / "data" / "processed")
    if everything:
        paths += [ROOT / ".venv", ROOT / "api" / "node_modules", ROOT / "web" / "node_modules"]
    return [p for p in paths if p.exists()]


def _safe_to_delete(path: Path) -> bool:
    try:
        relp = path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return False
    if relp in ("", "."):
        return False
    return not any(relp == p or relp.startswith(p + "/") for p in PROTECTED)


def task_clean(ctx: Ctx, args: argparse.Namespace, extra: list[str]) -> None:
    ctx.note("removes build outputs and caches; never touches data/raw, data/interim, models/ or reports/")
    if state_alive(load_state()):
        raise TaskError("a background stack is running - stop it first (`python scripts/run.py serve --stop`)")
    if args.all and Path(sys.executable).resolve().is_relative_to((ROOT / ".venv").resolve()):
        raise TaskError("`clean --all` deletes .venv - run it with the system Python, not .venv's")
    targets = clean_targets(cache=args.cache, everything=args.all)
    if not targets:
        ctx.note("nothing to clean")
        return
    for path in targets:
        if not _safe_to_delete(path):
            ctx.warn(f"refusing to delete protected path {rel(path)}")
            continue
        print(f"{'[dry-run] would remove' if ctx.dry_run else 'removing'} {rel(path)}", flush=True)
        if not ctx.dry_run:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()


def task_status(ctx: Ctx, args: argparse.Namespace, extra: list[str]) -> None:
    state = load_state()
    services = (state or {}).get("services", {})
    mode = (state or {}).get("mode", "not recorded (foreground or not started)")
    ctx.note(f"background mode: {mode}")
    header = f"    {'SERVICE':<12}{'PORT':<7}{'STATE':<7}{'PID':<9}URL"
    print(header)
    with ThreadPoolExecutor(max_workers=len(SERVICES)) as pool:  # probes are slow on closed Windows ports
        states = list(pool.map(service_up, SERVICES))
    for svc, up in zip(SERVICES, states, strict=True):
        pid = services.get(svc.name, {}).get("pid")
        pid_txt = str(pid) if pid and pid_alive(int(pid)) else "-"
        url = svc.health_url or f"localhost:{svc.port}"
        print(f"    {svc.label:<12}{svc.port:<7}{'up' if up else 'down':<7}{pid_txt:<9}{url}", flush=True)


def task_human_steps(ctx: Ctx, args: argparse.Namespace, extra: list[str]) -> None:
    py = str(venv_python()) if venv_python().exists() else sys.executable
    run(ctx, Cmd([ctx.python or py, "scripts/check_human_steps.py", *extra]))


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Task:
    name: str
    help: str
    func: Callable[[Ctx, argparse.Namespace, list[str]], None]
    configure: Callable[[argparse.ArgumentParser], None] | None = None
    passthrough: bool = False


def _cfg_setup(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cpu", action="store_true", help="force CPU torch wheels even if an NVIDIA GPU is present")
    p.add_argument("--reinstall-torch", action="store_true", help="reinstall torch even if a matching build exists")
    p.add_argument("--skip-python", action="store_true", help="skip the Python environment")
    p.add_argument("--skip-node", action="store_true", help="skip npm / prisma / playwright")


def _cfg_data(p: argparse.ArgumentParser) -> None:
    p.add_argument("--skip-download", action="store_true", help="start at inspect_datasets.py")


def _cfg_train(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-resume", action="store_true", help="do not pass --resume to train_all.py")


def _cfg_serve(p: argparse.ArgumentParser) -> None:
    p.add_argument("--background", action="store_true", help="detach; pid file data/run/stack.json")
    p.add_argument("--stop", action="store_true", help="stop a background stack")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--native", action="store_true", help="force native mode even if Docker exists")
    group.add_argument("--docker", action="store_true", help="force Docker Compose")
    p.add_argument("--no-build", action="store_true", help="skip `npm run build` for api and web")
    p.add_argument("--timeout", type=float, default=None, help="health-check timeout per service (s)")


def _cfg_e2e(p: argparse.ArgumentParser) -> None:
    p.add_argument("--start", action="store_true", help="start the stack in the background if it is not up")


def _cfg_demo(p: argparse.ArgumentParser) -> None:
    group = p.add_mutually_exclusive_group()
    group.add_argument("--native", action="store_true", help="force native mode")
    group.add_argument("--docker", action="store_true", help="force Docker Compose")
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")


COMPONENTS: tuple[str, ...] = ("python", "api", "web")


def _cfg_components(p: argparse.ArgumentParser) -> None:
    p.add_argument("components", nargs="*", default=[], metavar="component",
                   help="subset of python/api/web (default: all)")


def selected_components(args: argparse.Namespace) -> list[str]:
    comps = list(getattr(args, "components", []) or COMPONENTS)
    unknown = [c for c in comps if c not in COMPONENTS]
    if unknown:
        raise TaskError(f"unknown component(s) {', '.join(unknown)}; choose from {', '.join(COMPONENTS)}", 2)
    return comps


def _cfg_clean(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cache", action="store_true", help="also remove data/processed (preprocessed image cache)")
    p.add_argument("--all", action="store_true", help="also remove .venv and node_modules (implies --cache)")


TASK_LIST: tuple[Task, ...] = (
    Task("setup", "python venv (+ CUDA 12.8 or CPU torch) and node deps", task_setup, _cfg_setup),
    Task("gpu-check", "GPU, VRAM, CUDA; writes configs/gpu_profile.yaml; speed test", task_gpu_check,
         passthrough=True),
    Task("data", "download + inspect + manifest + preprocess cache (skips and logs missing datasets)", task_data,
         _cfg_data, passthrough=True),
    Task("train", "all training on the local GPU (resumable)", task_train, _cfg_train, passthrough=True),
    Task("eval", "LODO, soft-label ablation, explainability, adult-data study, safety", task_eval, passthrough=True),
    Task("export", "ONNX release bundle + model cards", task_export, passthrough=True),
    Task("serve", "docker compose up, or native db + ml-service + api + web", task_serve, _cfg_serve),
    Task("e2e", "Playwright on the running stack", task_e2e, _cfg_e2e, passthrough=True),
    Task("demo", "seed demo data and open the app", task_demo, _cfg_demo),
    Task("test", "python + api + web unit tests", task_test, _cfg_components, passthrough=True),
    Task("lint", "ruff (or syntax check) + api/web eslint", task_lint, _cfg_components),
    Task("clean", "remove build outputs and caches (never raw data or models)", task_clean, _cfg_clean),
    Task("status", "which services are up", task_status),
    Task("human-steps", "report human-only steps H1-H6 (scripts/check_human_steps.py)", task_human_steps,
         passthrough=True),
)
TASKS: dict[str, Task] = {t.name: t for t in TASK_LIST}


def task_table() -> str:
    width = max(len(t.name) for t in TASK_LIST)
    return "\n".join(f"  {t.name:<{width}}  {t.help}" for t in TASK_LIST)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    common.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS,
                        help="print the commands without executing anything")
    common.add_argument("--python", default=argparse.SUPPRESS, help="interpreter for project scripts")
    parser = argparse.ArgumentParser(
        prog="python scripts/run.py", allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Cross-platform task runner (CLAUDE.md B11). `make <target>` calls this.",
        epilog="targets:\n" + task_table() + f"\n\n{DISCLAIMER}",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the commands without executing anything")
    parser.add_argument("--python", default=None, help="interpreter for project scripts (default .venv)")
    parser.add_argument("--list", action="store_true", help="list targets and exit")
    sub = parser.add_subparsers(dest="target", metavar="target")
    for task in TASK_LIST:
        sp = sub.add_parser(task.name, parents=[common], help=task.help, description=task.help, allow_abbrev=False)
        if task.configure:
            task.configure(sp)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    parser = build_parser()
    args, extra = parser.parse_known_args(list(argv) if argv is not None else None)
    if args.list or not args.target:
        print("targets:\n" + task_table())
        return 0
    task = TASKS[args.target]
    if extra and extra[0] == "--":
        extra = extra[1:]
    if extra and not task.passthrough:
        parser.error(f"unrecognized arguments for `{task.name}`: {' '.join(extra)}")
    ctx = Ctx(dry_run=bool(args.dry_run) or os.environ.get("ROP_DRY_RUN") == "1", python=args.python)
    ctx.say(f"{task.name}: {task.help}{'  [dry-run]' if ctx.dry_run else ''}")
    started = time.monotonic()
    try:
        task.func(ctx, args, extra)
    except TaskError as exc:
        print(f"\nERROR [{task.name}]: {exc}", file=sys.stderr, flush=True)
        return exc.code
    except KeyboardInterrupt:
        print(f"\nERROR [{task.name}]: interrupted by user", file=sys.stderr, flush=True)
        return 130
    ctx.say(f"{task.name}: finished in {time.monotonic() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

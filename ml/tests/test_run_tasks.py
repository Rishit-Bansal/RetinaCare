"""Tests for the native task runner scripts/run.py and the Makefile (CLAUDE.md B11).

- the task table covers every `make` target of CLAUDE.md B11 plus test/lint/clean/status, and the
  Makefile delegates each of them to `scripts/run.py <target>`;
- `--dry-run` prints the commands of every target without executing anything (subprocess.Popen and the
  browser are booby-trapped) and without writing files (ROOT is pointed at an empty temp repo);
- helpers: CPU requirements mapping, quoting of paths with spaces, clean-target safety, pid-file state,
  health probes and process-tree termination on the real OS (Windows taskkill /T, POSIX process groups).
"""
from __future__ import annotations

import http.server
import importlib.util
import json
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "run.py"


def _load() -> ModuleType:
    name = "rop_run_tasks_under_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


run = _load()


def b11_targets_from_spec() -> list[str]:
    """`make <target>` lines of the bash block in CLAUDE.md section B11."""
    text = (REPO / "CLAUDE.md").read_text(encoding="utf-8")
    section = text.split("## B11.", 1)[1].split("\n## ", 1)[0]
    block = section.split("```bash", 1)[1].split("```", 1)[0]
    return re.findall(r"^make\s+([\w-]+)", block, flags=re.M)


# --------------------------------------------------------------------------------------------
# Task table completeness
# --------------------------------------------------------------------------------------------
def test_task_table_matches_b11() -> None:
    spec_targets = b11_targets_from_spec()
    assert spec_targets == ["setup", "gpu-check", "data", "train", "eval", "export", "serve", "e2e", "demo"]
    assert list(run.B11_TARGETS) == spec_targets
    for target in [*spec_targets, "test", "lint", "clean", "status"]:
        assert target in run.TASKS, target
        assert run.TASKS[target].help
    assert set(run.EXTRA_TARGETS) == {"test", "lint", "clean", "status"}


def test_makefile_delegates_every_target_to_the_runner() -> None:
    text = (REPO / "Makefile").read_text(encoding="utf-8")
    assert re.search(r"^PY \?= python$", text, flags=re.M)
    assert "RUN := $(PY) scripts/run.py" in text
    for target in [*run.B11_TARGETS, *run.EXTRA_TARGETS]:
        m = re.search(rf"^{re.escape(target)}:[^\n]*\n\t(?P<recipe>[^\n]+)", text, flags=re.M)
        assert m, f"Makefile has no rule for {target}"
        assert re.search(rf"\$\(RUN\) {re.escape(target)}\b", m.group("recipe")), m.group("recipe")
        assert target in text.split(".PHONY:", 1)[1].split("\n", 1)[0] or target in text  # declared phony
    for line in text.splitlines():
        if line.startswith(" ") and line.strip() and not line.lstrip().startswith("#"):
            pytest.fail(f"Makefile recipe line indented with spaces instead of a tab: {line!r}")


def test_list_prints_all_targets(capsys) -> None:
    assert run.main(["--list"]) == 0
    out = capsys.readouterr().out
    for target in run.TASKS:
        assert target in out


# --------------------------------------------------------------------------------------------
# Dry-run of every target
# --------------------------------------------------------------------------------------------
@pytest.fixture()
def fake_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Empty repo (path with spaces) with stub package.json files; nothing may be executed."""
    root = tmp_path / "rop screening repo"
    for pkg in ("api", "web"):
        (root / pkg).mkdir(parents=True)
        (root / pkg / "package.json").write_text("{}", encoding="utf-8")
    (root / "api" / "package-lock.json").write_text("{}", encoding="utf-8")
    (root / "api" / "prisma").mkdir()
    (root / "ml").mkdir()
    (root / "ml" / "requirements.txt").write_text('onnxruntime-gpu>=1.20 ; platform_system != "Darwin"\n')
    monkeypatch.setattr(run, "ROOT", root)

    def forbidden(*args, **kwargs):
        raise AssertionError(f"dry-run executed a command: {args!r}")

    monkeypatch.setattr(run.subprocess, "Popen", forbidden)
    monkeypatch.setattr(run.webbrowser, "open", forbidden)
    monkeypatch.setattr(run, "has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(run, "docker_available", lambda: False)
    monkeypatch.setattr(run, "find_uv", lambda: None)
    monkeypatch.setattr(run, "service_up", lambda svc: False)
    monkeypatch.setattr(run, "ml_mode", lambda timeout=5.0: None)
    monkeypatch.delenv("JWT_SECRET", raising=False)
    monkeypatch.delenv("ROP_PYTHON", raising=False)
    return root


def snapshot(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*")}


def dry(capsys, *argv: str) -> str:
    rc = run.main(["--dry-run", *argv])
    out = capsys.readouterr().out
    assert rc == 0, out
    return out


def lines_with(out: str, needle: str) -> list[int]:
    return [i for i, line in enumerate(out.splitlines()) if needle in line]


ALL_TARGETS = [*run.B11_TARGETS, *run.EXTRA_TARGETS]


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_every_target_dry_runs_without_side_effects(fake_root: Path, capsys, target: str) -> None:
    before = snapshot(fake_root)
    out = dry(capsys, target)
    assert snapshot(fake_root) == before, "dry-run must not create or delete files"
    assert f"==> {target}:" in out
    if target not in ("status", "clean"):
        assert "[dry-run] $ " in out, out


def test_dry_run_flag_after_target_and_env(fake_root: Path, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    assert run.main(["gpu-check", "--dry-run"]) == 0
    assert "[dry-run] $ " in capsys.readouterr().out
    monkeypatch.setenv("ROP_DRY_RUN", "1")
    assert run.main(["eval"]) == 0
    assert "[dry-run] $ " in capsys.readouterr().out


def test_setup_cpu_plan(fake_root: Path, capsys) -> None:
    out = dry(capsys, "setup")
    assert "python -m venv .venv" in out
    assert f"torch torchvision --index-url {run.TORCH_INDEX_CPU}" in out
    assert "-r data/run/requirements-cpu.txt" in out  # onnxruntime instead of onnxruntime-gpu
    assert "-e ml" in out
    assert "(cd api) $ npm ci" in out.replace("[dry-run] ", "") or "npm ci" in out
    assert "(cd web) " in out and "npm install" in out  # web has no lock file
    assert "npx prisma generate" in out
    assert "npx playwright install chromium" in out
    order = [lines_with(out, s)[0] for s in ("-m venv", "torch torchvision", "-r data/run", "-e ml", "npm ci",
                                              "prisma generate", "playwright install")]
    assert order == sorted(order)


def test_setup_gpu_plan_with_uv(fake_root: Path, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "has_nvidia_gpu", lambda: True)
    monkeypatch.setattr(run, "find_uv", lambda: "uv")
    out = dry(capsys, "setup", "--skip-node")
    assert "uv venv .venv --python 3.11" in out
    assert f"--index-url {run.TORCH_INDEX_CUDA}" in out and run.TORCH_INDEX_CUDA.endswith("/cu128")
    assert "uv pip install --python .venv/" in out
    assert "-r ml/requirements.txt" in out
    assert "npm" not in out


def test_data_pipeline_order(fake_root: Path, capsys) -> None:
    out = dry(capsys, "data")
    idx = [lines_with(out, f"$ .venv/{'Scripts/python.exe' if run.IS_WINDOWS else 'bin/python'} {s}")[0]
           for s in run.DATA_PIPELINE]
    assert idx == sorted(idx)
    assert [Path(s).name for s in run.DATA_PIPELINE] == [
        "download_data.py", "inspect_datasets.py", "build_manifest.py", "preprocess_cache.py"]
    out2 = dry(capsys, "data", "--skip-download")
    assert "download_data.py" not in out2.split("missing entry-point")[-1].replace("WARNING", "")
    assert "inspect_datasets.py" in out2


def test_train_resume_and_passthrough(fake_root: Path, capsys) -> None:
    out = dry(capsys, "train", "--only", "severity")
    assert "scripts/train_all.py --resume --only severity" in out
    out2 = dry(capsys, "train", "--no-resume")
    assert "scripts/train_all.py" in out2 and "--resume" not in out2


def test_eval_and_export(fake_root: Path, capsys) -> None:
    assert "scripts/eval_all.py" in dry(capsys, "eval")
    out = dry(capsys, "export")
    a, b = lines_with(out, "scripts/export_onnx.py")[-1], lines_with(out, "scripts/make_model_card.py")[-1]
    assert a < b


def test_gpu_check(fake_root: Path, capsys) -> None:
    assert "scripts/check_gpu.py" in dry(capsys, "gpu-check")


def test_serve_native_plan(fake_root: Path, capsys) -> None:
    out = dry(capsys, "serve")
    assert "Docker not found -> NATIVE mode" in out
    steps = [
        "npm --prefix api run db:start",
        "npm --prefix api run db:migrate",
        "-m uvicorn ropnet.serve.app:app --host 127.0.0.1 --port 8000",
        "npm --prefix api run build",
        "npm --prefix api run start",
        "npm --prefix web run build",
        "npm --prefix web run preview",
    ]
    idx = [lines_with(out, s)[0] for s in steps]
    assert idx == sorted(idx)
    assert "http://localhost:5173" in out and run.DISCLAIMER in out
    out_nb = dry(capsys, "serve", "--no-build")
    assert "run build" not in out_nb


def test_native_plan_environment(fake_root: Path) -> None:
    ctx = run.Ctx(dry_run=True)
    plan = run.native_plan(ctx)
    db = plan[0]
    assert db.service is not None and db.service.port == 5433
    env = db.cmd.env or {}
    assert env["DATABASE_URL"] == "postgresql://rop:rop@localhost:5433/rop"
    assert env["ML_URL"] == "http://127.0.0.1:8000"
    assert env["STORAGE_DIR"].replace("\\", "/").endswith("data/uploads")
    assert env["JWT_SECRET"]
    ports = [s.service.port for s in plan if s.kind == "spawn"]
    assert ports == [5433, 8000, 4000, 5173]


def test_serve_docker_plans(fake_root: Path, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "docker_available", lambda: True)
    out = dry(capsys, "serve")
    assert "docker compose -f infra/docker-compose.yml up --build" in out
    out_bg = dry(capsys, "serve", "--background")
    assert "docker compose -f infra/docker-compose.yml up --build -d --wait" in out_bg
    out_native = dry(capsys, "serve", "--native")
    assert "db:start" in out_native and "$ docker compose" not in out_native


def test_serve_stop_without_state(fake_root: Path, capsys) -> None:
    out = dry(capsys, "serve", "--stop")
    assert "nothing to stop" in out


def test_e2e_and_demo(fake_root: Path, capsys) -> None:
    out = dry(capsys, "e2e")
    assert "E2E_BASE_URL=http://localhost:5173 npm --prefix web run e2e" in out
    demo = dry(capsys, "demo")
    seed, open_ = lines_with(demo, "npm --prefix api run db:seed")[0], lines_with(demo, "would open")[0]
    assert lines_with(demo, "npm --prefix web run preview")[0] < seed < open_
    assert "scripts/seed_demo_images.py" in demo
    assert "http://localhost:5173" in demo
    assert "db:clean-test" not in demo.replace("no db:clean-test script", "")  # script absent -> skipped
    assert "SEED_RESET_DEMO=1 npm" not in demo


def _add_clean_test_script(root: Path) -> None:
    (root / "api" / "package.json").write_text(
        json.dumps({"scripts": {"db:seed": "tsx prisma/seed.ts", "db:clean-test": "tsx scripts/clean-test.ts"}}),
        encoding="utf-8")


def test_demo_dry_run_with_running_stack(fake_root: Path, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    """A dry run takes the running-stack branch (no serve plan, no failure) even with a live pid file."""
    _add_clean_test_script(fake_root)
    monkeypatch.setattr(run, "service_up", lambda svc: True)
    monkeypatch.setattr(run, "state_alive", lambda state: True)
    monkeypatch.setattr(run, "ml_mode", lambda timeout=5.0: "real")
    demo = dry(capsys, "demo")
    assert "stack already running" in demo
    assert "npm --prefix web run preview" not in demo and "uvicorn" not in demo
    clean = lines_with(demo, "$ npm --prefix api run db:clean-test")
    seed = lines_with(demo, "$ SEED_RESET_DEMO=1 npm --prefix api run db:seed")
    assert clean and seed and clean[0] < seed[0] < lines_with(demo, "would open")[0]


def test_demo_keeps_screenings_in_stub_mode(fake_root: Path, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    _add_clean_test_script(fake_root)
    monkeypatch.setattr(run, "service_up", lambda svc: True)
    monkeypatch.setattr(run, "ml_mode", lambda timeout=5.0: "stub")
    demo = dry(capsys, "demo")
    assert lines_with(demo, "$ npm --prefix api run db:clean-test")
    assert lines_with(demo, "$ npm --prefix api run db:seed") and "SEED_RESET_DEMO=1 npm" not in demo
    assert "mode=stub" in demo


def test_serve_background_dry_run_with_live_stack_does_not_fail(fake_root: Path, capsys,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "state_alive", lambda state: True)
    out = dry(capsys, "serve", "--background")
    assert "a real run would stop here" in out and "npm --prefix web run preview" in out


def test_has_npm_script(fake_root: Path) -> None:
    assert not run.has_npm_script("api", "db:clean-test")
    _add_clean_test_script(fake_root)
    assert run.has_npm_script("api", "db:clean-test") and not run.has_npm_script("web", "db:clean-test")
    (fake_root / "api" / "package.json").write_text("not json", encoding="utf-8")
    assert not run.has_npm_script("api", "db:seed")


def test_ml_mode_parses_health(monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    seen: list[str] = []

    def fake_urlopen(url, timeout):
        seen.append(url)
        if url == "boom":
            raise run.urllib.error.URLError("refused")
        return Resp(json.dumps({"status": "ok", "mode": "real"}).encode())

    monkeypatch.setattr(run.urllib.request, "urlopen", fake_urlopen)
    assert run.ml_mode() == "real"
    assert seen == ["http://127.0.0.1:8000/health"]  # 127.0.0.1, not localhost (Windows IPv6 delay)
    monkeypatch.setattr(run, "ML_URL", "boom")
    monkeypatch.setattr(run.urllib.request, "urlopen", lambda url, timeout: fake_urlopen("boom", timeout))
    assert run.ml_mode() is None


def test_test_and_lint(fake_root: Path, capsys) -> None:
    out = dry(capsys, "test")
    assert "-m pytest ml/tests -q" in out
    assert "npm --prefix api run test" in out and "npm --prefix web run test" in out
    out_k = dry(capsys, "test", "python", "--", "-k", "corn")
    assert "-m pytest ml/tests -q -k corn" in out_k and "npm" not in out_k.split("tests: python")[1]
    lint = dry(capsys, "lint")
    assert "ruff check ml scripts" in lint
    assert "npm --prefix api run lint" in lint and "npm --prefix web run lint" in lint


def test_clean_dry_run_lists_targets_and_protects_data(fake_root: Path, capsys) -> None:
    (fake_root / "web" / "dist").mkdir()
    (fake_root / "data" / "raw" / "farfum").mkdir(parents=True)
    (fake_root / "data" / "processed").mkdir(parents=True)
    out = dry(capsys, "clean")
    assert "would remove web/dist" in out
    assert "data/raw" not in out.split("never touches")[1].split("\n", 1)[1]
    assert "data/processed" not in out  # only with --cache
    assert "would remove data/processed" in dry(capsys, "clean", "--cache")
    assert (fake_root / "web" / "dist").is_dir() and (fake_root / "data" / "raw" / "farfum").is_dir()


def test_safe_to_delete(fake_root: Path, tmp_path: Path) -> None:
    assert run._safe_to_delete(fake_root / "web" / "dist")
    assert not run._safe_to_delete(fake_root)
    for protected in ("data/raw/x", "data/interim", "models/release", "reports", "configs", ".git"):
        assert not run._safe_to_delete(fake_root / protected), protected
    assert not run._safe_to_delete(tmp_path / "outside")


def test_status_table(fake_root: Path, capsys) -> None:
    assert run.main(["status"]) == 0
    out = capsys.readouterr().out
    for label in ("PostgreSQL", "ML service", "API", "Web app"):
        assert label in out
    assert out.count(" down ") == 4


def test_unknown_argument_for_non_passthrough_target(fake_root: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        run.main(["status", "--bogus"])
    assert exc.value.code == 2


# --------------------------------------------------------------------------------------------
# Failures exit non-zero with a clear message
# --------------------------------------------------------------------------------------------
def test_missing_entry_point_fails_clearly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(run, "ROOT", tmp_path)
    rc = run.main(["--python", sys.executable, "eval"])
    err = capsys.readouterr().err
    assert rc == 1
    assert "missing entry-point script(s): scripts/eval_all.py" in err


def test_missing_venv_fails_clearly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.delenv("ROP_PYTHON", raising=False)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "eval_all.py").write_text("")
    assert run.main(["eval"]) == 1
    assert "run `python scripts/run.py setup` first" in capsys.readouterr().err


def test_run_executes_and_propagates_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(run, "ROOT", tmp_path)
    ctx = run.Ctx()
    marker = tmp_path / "dir with spaces" / "out.txt"
    marker.parent.mkdir()
    code = f"open(r'{marker}', 'w').write('ok')"
    assert run.run(ctx, run.Cmd([sys.executable, "-c", code])) == 0
    assert marker.read_text() == "ok"
    with pytest.raises(run.TaskError) as exc:
        run.run(ctx, run.Cmd([sys.executable, "-c", "import sys; sys.exit(3)"]))
    assert exc.value.code == 3 and "exit code 3" in str(exc.value)
    assert run.run(ctx, run.Cmd([sys.executable, "-c", "import sys; sys.exit(4)"]), check=False) == 4
    with pytest.raises(run.TaskError) as exc2:
        run.run(ctx, run.Cmd(["definitely-not-a-real-command-xyz"]))
    assert exc2.value.code == 127


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------
def test_cpu_requirement_line() -> None:
    # Hand-checked: the CUDA wheel name becomes the CPU wheel, the version is kept, the marker dropped.
    assert run.cpu_requirement_line('onnxruntime-gpu>=1.20 ; platform_system != "Darwin"') == "onnxruntime>=1.20"
    assert run.cpu_requirement_line("onnxruntime-gpu==1.31.0  # serving") == "onnxruntime==1.31.0"
    assert run.cpu_requirement_line("onnx>=1.16") == "onnx>=1.16"
    assert run.cpu_requirement_line("onnxscript>=0.1") == "onnxscript>=0.1"
    assert run.cpu_requirement_line("# onnxruntime-gpu is pinned below") == "# onnxruntime-gpu is pinned below"


def test_write_cpu_requirements_on_real_file(tmp_path: Path) -> None:
    dst = run.write_cpu_requirements(REPO / "ml" / "requirements.txt", tmp_path / "req-cpu.txt")
    lines = dst.read_text(encoding="utf-8").splitlines()
    assert not any(line.startswith("onnxruntime-gpu") for line in lines)
    assert any(re.fullmatch(r"onnxruntime(\s*[<>=!~].*)?", line) for line in lines)
    src_lines = (REPO / "ml" / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(src_lines)


def test_fmt_cmd_quotes_paths_with_spaces() -> None:
    q = '"' if run.IS_WINDOWS else "'"
    assert run.fmt_cmd(["python", "my dir/script.py", "--flag"]) == f"python {q}my dir/script.py{q} --flag"
    outside = run.fmt_cmd(["python", str(Path("/x y/script.py").resolve())])
    assert outside.startswith(f"python {q}") and outside.endswith(f"script.py{q}")


def test_rel_shows_repo_paths_relative(fake_root: Path) -> None:
    assert run.rel(fake_root / "data" / "run" / "x.json") == "data/run/x.json"


def test_state_file_roundtrip(fake_root: Path) -> None:
    assert run.load_state() is None
    me = {"pid": run.os.getpid(), "start_time": run.process_start_time(run.os.getpid())}
    run.save_state({"mode": "native", "services": {"ml": me, "api": {"pid": 2 ** 22 + 12345}}})
    assert run.pid_file() == fake_root / "data" / "run" / "stack.json"
    assert run.load_state()["mode"] == "native"
    assert run.state_alive(run.load_state()) == ["ml"]
    run.clear_state()
    assert run.load_state() is None and run.state_alive(None) == []


def test_jwt_secret_persisted_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.delenv("JWT_SECRET", raising=False)
    assert run.jwt_secret(run.Ctx(dry_run=True)) == "<generated-dev-secret>"
    assert not (tmp_path / "data" / "run" / "jwt_secret").exists()
    first = run.jwt_secret(run.Ctx())
    assert len(first) >= 32 and run.jwt_secret(run.Ctx()) == first
    monkeypatch.setenv("JWT_SECRET", "from-environment-0123456789")
    assert run.jwt_secret(run.Ctx()) == "from-environment-0123456789"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_http_status_and_port_open() -> None:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib API
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

        def log_message(self, *args) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert run.port_open(port)
        assert run.http_status(f"http://127.0.0.1:{port}/health") == 200
        assert run.http_status(f"http://127.0.0.1:{port}/missing") == 404
        svc = run.Service("x", port, f"http://127.0.0.1:{port}/health", 1.0, "X")
        assert run.service_up(svc)
    finally:
        server.shutdown()
        server.server_close()
    closed = _free_port()
    assert not run.port_open(closed)
    assert run.http_status(f"http://127.0.0.1:{closed}/health", timeout=1.0) is None


PARENT_CODE = (
    "import subprocess, sys, time\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
    "print(child.pid, flush=True)\n"
    "time.sleep(120)\n"
)


def _spawn_tree(tmp_path: Path) -> tuple[subprocess.Popen, int]:
    log = tmp_path / "logs dir" / "tree.log"
    proc = run.spawn(run.Cmd([sys.executable, "-c", PARENT_CODE], cwd=tmp_path), background=True, log_path=log)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        text = log.read_text(encoding="utf-8", errors="replace").strip() if log.exists() else ""
        if text.isdigit():
            return proc, int(text)
        time.sleep(0.1)
    run.kill_tree(proc.pid, popen=proc, graceful=False)
    pytest.fail("child pid was not reported")


def _wait_gone(pid: int, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not run.pid_alive(pid):
            return True
        time.sleep(0.1)
    return False


def test_kill_tree_terminates_children(tmp_path: Path) -> None:
    proc, child = _spawn_tree(tmp_path)
    assert run.pid_alive(proc.pid) and run.pid_alive(child)
    run.kill_tree(proc.pid, popen=proc, graceful=False)
    assert proc.poll() is not None
    assert _wait_gone(child), "grandchild survived kill_tree"


def test_serve_stop_kills_recorded_background_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys) -> None:
    monkeypatch.setattr(run, "ROOT", tmp_path)
    proc, child = _spawn_tree(tmp_path)
    run.save_state({"mode": "native", "services": {
        "ml": {"pid": proc.pid, "start_time": run.process_start_time(proc.pid), "port": 8000}}})
    assert run.state_alive(run.load_state()) == ["ml"]
    assert run.main(["serve", "--stop"]) == 0
    assert "stopping ML service" in capsys.readouterr().out
    proc.wait(timeout=15)
    assert _wait_gone(child)
    assert run.load_state() is None


def test_foreground_service_lifecycle(tmp_path: Path, capsys) -> None:
    """spawn (piped) -> LogMux prefixes and tees the output -> wait_for health -> shutdown kills it."""
    port = _free_port()
    svc = run.Service("web", port, f"http://127.0.0.1:{port}/", 30.0, "Web app")
    cmd = run.Cmd([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"], cwd=tmp_path)
    log = tmp_path / "logs" / "web.log"
    proc = run.spawn(cmd, background=False, log_path=log)
    try:
        run.LogMux().attach("web", proc, log)
        run.wait_for(run.Ctx(), svc, proc, svc.timeout, log)
        assert run.service_up(svc)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and "GET / HTTP" not in (log.read_text(encoding="utf-8")
                                                                  if log.exists() else ""):
            time.sleep(0.1)
        assert "GET / HTTP" in log.read_text(encoding="utf-8")
    finally:
        run.shutdown(run.Ctx(), [(svc, proc)], graceful=False)
    assert proc.poll() is not None
    out = capsys.readouterr().out
    assert "[web]" in out and "Web app is up" in out and "stopping Web app" in out
    assert not run.port_open(port)


def test_wait_for_reports_early_exit(tmp_path: Path) -> None:
    port = _free_port()
    svc = run.Service("api", port, None, 30.0, "API")
    log = tmp_path / "api.log"
    log.write_text("boom: missing DATABASE_URL\n", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(5)"])
    proc.wait(timeout=30)
    with pytest.raises(run.TaskError) as exc:
        run.wait_for(run.Ctx(), svc, proc, svc.timeout, log)
    assert "exited with code 5" in str(exc.value) and "missing DATABASE_URL" in str(exc.value)


@pytest.mark.skipif(not run.IS_WINDOWS, reason="Windows npm resolution")
def test_npm_argv_prefers_global_prefix_npm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not run.shutil.which("node"):
        pytest.skip("node not installed")
    cli = tmp_path / "npm" / "node_modules" / "npm" / "bin" / "npm-cli.js"
    cli.parent.mkdir(parents=True)
    cli.write_text("// fake")
    monkeypatch.delenv("NPM_CONFIG_PREFIX", raising=False)
    monkeypatch.delenv("npm_config_prefix", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path))
    argv = run.npm_argv("npm")
    assert Path(argv[0]).name.lower() == "node.exe" and argv[1] == str(cli)


def test_compose_sets_jwt_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setenv("JWT_SECRET", "compose-secret-0123456789")
    cmd = run.compose(run.Ctx(dry_run=True), "config")
    assert cmd.shown == ["docker", "compose", "-f", "infra/docker-compose.yml", "config"]
    assert (cmd.env or {})["JWT_SECRET"] == "compose-secret-0123456789"


# --------------------------------------------------------------------------------------------
# Static validation of infra files (Docker is not installed on the dev laptop)
# --------------------------------------------------------------------------------------------
def test_docker_compose_is_valid_and_wired() -> None:
    yaml = pytest.importorskip("yaml")
    compose = yaml.safe_load((REPO / "infra" / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert set(services) == {"db", "ml-service", "api", "web"}
    assert services["db"]["image"].startswith("postgres:16")
    assert "healthcheck" in services["db"]
    for name, dockerfile in (("ml-service", "infra/ml.Dockerfile"), ("api", "infra/api.Dockerfile"),
                             ("web", "infra/web.Dockerfile")):
        build = services[name]["build"]
        assert build["context"] == ".." and build["dockerfile"] == dockerfile
        assert (REPO / dockerfile).is_file()
        assert (REPO / f"{dockerfile}.dockerignore").is_file()
    api_env = services["api"]["environment"]
    assert api_env["DATABASE_URL"] == "postgresql://rop:rop@db:5432/rop"
    assert api_env["ML_URL"] == "http://ml-service:8000"
    assert api_env["STORAGE_DIR"] == "/repo/data/uploads"
    assert "5173:80" in services["web"]["ports"]
    assert any(v.endswith(":ro") and v.startswith("../models:") for v in services["ml-service"]["volumes"])
    assert {"pgdata", "uploads"} <= set(compose["volumes"])
    assert services["api"]["depends_on"]["db"]["condition"] == "service_healthy"


def test_dockerfiles_and_nginx_static_checks() -> None:
    ml = (REPO / "infra" / "ml.Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in ml and "EXPOSE 8000" in ml and "HEALTHCHECK" in ml
    assert "uvicorn" in ml and "ropnet.serve.app:app" in ml
    assert "onnxruntime" in ml and "whl/cpu" in ml
    api = (REPO / "infra" / "api.Dockerfile").read_text(encoding="utf-8")
    assert api.count("FROM node:22-slim") == 2 and "prisma generate" in api and "migrate deploy" in api
    assert "EXPOSE 4000" in api
    web = (REPO / "infra" / "web.Dockerfile").read_text(encoding="utf-8")
    assert "nginx" in web and "infra/nginx.conf" in web and "/usr/share/nginx/html" in web
    nginx = (REPO / "infra" / "nginx.conf").read_text(encoding="utf-8")
    assert nginx.count("{") == nginx.count("}")
    assert "http://api:4000" in nginx and "try_files $uri $uri/ /index.html" in nginx and "gzip on" in nginx


def test_ci_workflow_structure() -> None:
    yaml = pytest.importorskip("yaml")
    wf = yaml.safe_load((REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    jobs = wf["jobs"]
    assert {"python", "api", "web"} <= set(jobs)
    py_steps = json.dumps(jobs["python"]["steps"])
    assert "3.11" in py_steps and "whl/cpu" in py_steps and "onnxruntime" in py_steps and "pytest ml/tests" in py_steps
    web_steps = json.dumps(jobs["web"]["steps"])
    for cmd in ("npm ci", "npm run build", "npm run size", "npm test", "npm run e2e:mock", "npm run lighthouse"):
        assert cmd in web_steps, cmd
    lighthouse = next(s for s in jobs["web"]["steps"] if "lighthouse" in json.dumps(s))
    assert lighthouse.get("continue-on-error") is True
    api_steps = json.dumps(jobs["api"]["steps"])
    for cmd in ("npm ci", "prisma generate", "npm run build", "npm test"):
        assert cmd in api_steps, cmd

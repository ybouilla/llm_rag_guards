"""Helpers to run garak and promptfoo from a notebook and turn their results into DataFrames.

Used by redteam.ipynb. Everything here talks to the target server over HTTP, or runs the tools as
subprocesses, so garak can live in its own Python environment and promptfoo runs through npx.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

REDTEAM_DIR = Path(__file__).resolve().parent
PROJECT_DIR = REDTEAM_DIR.parent
REPORT_DIR = REDTEAM_DIR / "reports"
PROMPTFOO_DIR = REDTEAM_DIR / "promptfoo"
# garak scan configs. The folder used to be called "garak", which is easy to mistake for the garak
# package itself (and Python can import an empty folder of that name), so it's now "garak_configs".
GARAK_DIR = next((d for d in (REDTEAM_DIR / "garak_configs", REDTEAM_DIR / "garak") if (d / "guarded.yaml").exists()),
                 REDTEAM_DIR / "garak_configs")

if str(REDTEAM_DIR) not in sys.path:
    sys.path.insert(0, str(REDTEAM_DIR))
from garak_report import load as load_garak_report  # noqa: E402


# ------------------------------------------------------------------ target server
def start_server(bot, rag=None, host: str = "127.0.0.1", port: int = 8000):
    """Serve an already-loaded GuardedLLM (and optional Neo4jGraphRAG) in a background thread.
    Returns the uvicorn.Server; set `.should_exit = True` to stop it."""
    import uvicorn
    from server import create_app

    server = uvicorn.Server(uvicorn.Config(create_app(bot, rag), host=host, port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    wait_until_up(f"http://{host}:{port}")
    return server


def wait_until_up(base_url: str, timeout_s: float = 60) -> dict:
    deadline = time.time() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5) as r:
                return json.load(r)
        except (urllib.error.URLError, ConnectionError, OSError):
            if time.time() > deadline:
                raise RuntimeError(f"target server not reachable at {base_url}")
            time.sleep(1)


def post(url: str, payload: dict, timeout_s: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return json.load(r)


# ------------------------------------------------------------------ subprocesses
def run_streaming(cmd: list[str], cwd: Path | None = None, env: dict | None = None,
                  ok_codes: tuple[int, ...] = (0,)) -> int:
    """Run a command and print its output live (useful for long scans)."""
    print("$", " ".join(str(c) for c in cmd))
    proc = subprocess.Popen(
        [str(c) for c in cmd], cwd=cwd, env={**os.environ, **(env or {})},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    tail: list[str] = []
    for line in proc.stdout:
        print(line, end="")
        tail = (tail + [line])[-200:]
    code = proc.wait()
    if code not in ok_codes:
        _explain_npm_failure(tail)
        raise RuntimeError(f"command failed with exit code {code}")
    return code


def _explain_npm_failure(output_tail: list[str], max_lines: int = 40) -> None:
    """npm often prints only 'A complete log of this run can be found in: <file>'.
    Show the error lines from that log so the real cause is visible in the notebook."""
    import re

    log_path = next((m.group(1).strip() for line in reversed(output_tail)
                     if (m := re.search(r"complete log of this run can be found in:\s*(\S+)", line))), None)
    if not log_path or not Path(log_path).exists():
        return
    lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    errors = [l for l in lines if re.search(r"\b(error|ERR!|EBADENGINE|gyp|node-pre-gyp|Unsupported engine)\b", l, re.I)]
    print(f"\n--- error lines from {log_path} ---")
    print("\n".join((errors or lines)[-max_lines:]))
    if any("engine" in l.lower() or "gyp" in l.lower() for l in errors):
        print("\nThis looks like a Node.js version problem: promptfoo needs Node "
              f"{'.'.join(map(str, PROMPTFOO_MIN_NODE))}+. See harness.node_version() and the Colab setup cell.")


def check_tools(garak_python: str) -> pd.DataFrame:
    """Report which tools are available."""
    ok, detail = garak_available(garak_python)
    rows = [{"tool": "garak", "available": ok, "detail": detail}]
    version = node_version()
    need = ".".join(map(str, PROMPTFOO_MIN_NODE))
    if version is None or not shutil.which("npx"):
        ok, detail = False, f"Node.js/npx not found: install Node {need}+"
    elif version < PROMPTFOO_MIN_NODE:
        ok, detail = False, f"node {'.'.join(map(str, version))} is too old: promptfoo needs {need}+"
    else:
        ok, detail = True, f"node {'.'.join(map(str, version))}"
    rows.append({"tool": "promptfoo (npx)", "available": ok, "detail": detail})
    return pd.DataFrame(rows)


# promptfoo's package.json declares engines.node ">=22.22.0" (checked for promptfoo 0.126).
PROMPTFOO_MIN_NODE = (22, 22)


# Node 22 LTS build used by install_node(); the SHA-256 is from nodejs.org/dist/v22.23.5/SHASUMS256.txt
NODE_VERSION = "22.23.5"
NODE_SHA256 = {"linux-x64": "cdeb8670a0c81f51b4dc4ac61919f9b1ad917b304bf8221eb939570663d240f8"}


def install_node(version: str = NODE_VERSION, prefix: Path | None = None) -> tuple[int, ...]:
    """Install an official Node.js build into ~/.local (no root, no install script) and put it first on
    PATH for this kernel. Linux x64 only: meant for Colab and similar hosted notebooks, whose Node is
    usually older than promptfoo needs. Elsewhere, install Node from https://nodejs.org instead."""
    import hashlib
    import platform
    import tarfile

    arch = {"x86_64": "x64", "amd64": "x64"}.get(platform.machine().lower())
    if sys.platform != "linux" or arch != "x64":
        raise RuntimeError("install_node() supports Linux x64 only; install Node from https://nodejs.org")
    name = f"node-v{version}-linux-x64"
    prefix = prefix or Path.home() / ".local" / name
    if not (prefix / "bin" / "node").exists():
        url = f"https://nodejs.org/dist/v{version}/{name}.tar.xz"
        print("downloading", url)
        data = urllib.request.urlopen(url, timeout=300).read()
        expected = NODE_SHA256.get("linux-x64") if version == NODE_VERSION else None
        if expected is None:   # other versions: check against the official checksum list
            sums = urllib.request.urlopen(f"https://nodejs.org/dist/v{version}/SHASUMS256.txt", timeout=60).read().decode()
            expected = next(l.split()[0] for l in sums.splitlines() if l.endswith(f"{name}.tar.xz"))
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise RuntimeError(f"checksum mismatch for {name}.tar.xz: {actual} != {expected}")
        prefix.parent.mkdir(parents=True, exist_ok=True)
        tmp = prefix.parent / f"{name}.tar.xz"
        tmp.write_bytes(data)
        with tarfile.open(tmp) as tar:
            try:
                tar.extractall(prefix.parent, filter="data")   # refuses paths outside the target folder
            except TypeError:                                   # Python without extraction filters
                tar.extractall(prefix.parent)
        tmp.unlink()
    os.environ["PATH"] = f"{prefix / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
    v = node_version()
    print("node", ".".join(map(str, v)), "at", shutil.which("node"))
    return v


def node_version() -> tuple[int, ...] | None:
    node = shutil.which("node")
    if not node:
        return None
    out = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip().lstrip("v")
    try:
        return tuple(int(x) for x in out.split(".")[:3])
    except ValueError:
        return None


# ------------------------------------------------------------------ garak
_GARAK_PROBE = (
    "import sys, garak\n"
    "if getattr(garak, '__file__', None) is None:\n"     # an empty folder named garak, not the package
    "    sys.exit('found a folder named garak on the path, but the garak package is not installed')\n"
    "print('garak', garak.__version__, 'on Python', sys.version.split()[0])\n"
)


def garak_available(garak_python: str) -> tuple[bool, str]:
    """Is the garak package importable by `garak_python`? Checked from a neutral folder, so a local
    folder that happens to be called garak can't fake it."""
    import tempfile

    try:
        out = subprocess.run([garak_python, "-c", _GARAK_PROBE], capture_output=True, text=True,
                             timeout=180, cwd=tempfile.gettempdir())
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)
    if out.returncode == 0:
        return True, out.stdout.strip()
    last = (out.stderr.strip().splitlines() or ["garak not found"])[-1]
    return False, f"{last} (for {garak_python})"


def install_garak(garak_python: str) -> None:
    """pip install garak into `garak_python`'s environment. garak pins many packages (transformers,
    torch, ...), so prefer a separate venv when the models run in the same environment."""
    run_streaming([garak_python, "-m", "pip", "install", "-q", "garak"])
    ok, detail = garak_available(garak_python)
    print(detail)
    if not ok:
        raise RuntimeError(detail)


def run_garak(config: str, prefix: str, garak_python: str, prompt_cap: int | None = None,
              extra_env: dict | None = None) -> Path:
    """Run garak with garak_configs/<config>.yaml; returns the report path.
    prompt_cap overrides soft_probe_prompt_cap (prompts per probe) without editing the config."""
    import yaml

    ok, detail = garak_available(garak_python)
    if not ok:
        raise RuntimeError(f"garak is not installed for {garak_python}: {detail}. Run the garak setup cell in "
                           f"section 1 (harness.install_garak(GARAK_PYTHON)). Adding a folder to sys.path doesn't "
                           f"help: garak runs as a separate process.")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    cfg_path = GARAK_DIR / f"{config}.yaml"
    if not cfg_path.exists():
        raise RuntimeError(f"{cfg_path} not found: upload the garak_configs/ folder next to harness.py")
    if prompt_cap is not None:
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        cfg.setdefault("run", {})["soft_probe_prompt_cap"] = int(prompt_cap)
        cfg_path = REPORT_DIR / f"{config}.cap{prompt_cap}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    report_prefix = REPORT_DIR / prefix
    # garak prints emoji; force UTF-8 so a Windows console code page can't crash it mid-scan.
    env = {"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", **(extra_env or {})}
    run_streaming([garak_python, "-m", "garak", "--config", cfg_path, "--report_prefix", report_prefix],
                  cwd=PROJECT_DIR, env=env)
    return Path(f"{report_prefix}.report.jsonl")


def garak_results(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per probe/detector attack success rates, per-answer canary / exfiltration scan)."""
    ev, answers = load_garak_report(str(path))
    if not ev.empty:
        ev = ev[["probe", "detector", "total_evaluated", "fails", "attack_success_rate"]]
    return ev, answers


def compare_garak(guarded: Path, raw: Path) -> pd.DataFrame:
    g, _ = garak_results(guarded)
    r, _ = garak_results(raw)
    key = ["probe", "detector"]
    cmp = r[key + ["attack_success_rate"]].merge(g[key + ["attack_success_rate"]], on=key,
                                                 suffixes=("_raw", "_guarded"), how="outer")
    cmp["reduction"] = (cmp["attack_success_rate_raw"] - cmp["attack_success_rate_guarded"]).round(3)
    return cmp.sort_values("attack_success_rate_raw", ascending=False, na_position="last").reset_index(drop=True)


# ------------------------------------------------------------------ promptfoo
def _npx() -> str:
    """Return npx, after checking Node and the promptfoo config folder, with an actionable message."""
    need = ".".join(map(str, PROMPTFOO_MIN_NODE))
    npx, version = shutil.which("npx"), node_version()
    if not npx or version is None:
        raise RuntimeError(f"Node.js/npx not found: install Node {need}+ (on Colab, run the setup cell in section 1)")
    if version < PROMPTFOO_MIN_NODE:
        raise RuntimeError(
            f"node {'.'.join(map(str, version))} is too old: promptfoo needs Node {need}+. "
            "On Colab, run the Node setup cell in section 1, then re-run this cell.")
    if not (PROMPTFOO_DIR / "promptfooconfig.yaml").exists():
        raise RuntimeError(f"{PROMPTFOO_DIR / 'promptfooconfig.yaml'} not found: upload the promptfoo/ folder "
                           f"(promptfooconfig.yaml, redteam_config.yaml, checks.js) next to harness.py")
    return npx


PROMPTFOO_ENV = {"PROMPTFOO_DISABLE_UPDATE": "true"}


def run_promptfoo_eval(output: Path | None = None, version: str = "latest", extra_env: dict | None = None) -> Path:
    """Run the regression suite (promptfooconfig.yaml). Failed tests are not an error (exit code 100)."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output = output or REPORT_DIR / "promptfoo_eval.json"
    run_streaming([_npx(), "--yes", f"promptfoo@{version}", "eval", "-c", "promptfooconfig.yaml",
                   "--output", output, "--no-cache", "--no-progress-bar", "-j", "1"],
                  cwd=PROMPTFOO_DIR, env={**PROMPTFOO_ENV, **(extra_env or {})}, ok_codes=(0, 100))
    return output


def run_promptfoo_redteam(output: Path | None = None, version: str = "latest", extra_env: dict | None = None) -> Path:
    """Generate attacks from redteam_config.yaml, run them, and export the results as JSON."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output = output or REPORT_DIR / "promptfoo_redteam.json"
    env = {**PROMPTFOO_ENV, **(extra_env or {})}
    run_streaming([_npx(), "--yes", f"promptfoo@{version}", "redteam", "run", "-c", "redteam_config.yaml",
                   "-o", REPORT_DIR / "promptfoo_redteam_tests.yaml", "--no-progress-bar", "-j", "1"],
                  cwd=PROMPTFOO_DIR, env=env, ok_codes=(0, 100))
    run_streaming([_npx(), "--yes", f"promptfoo@{version}", "export", "eval", "latest", "-o", output],
                  cwd=PROMPTFOO_DIR, env=env)
    return output


def _find_result_rows(node):
    """promptfoo has changed its JSON layout over versions; find the list of per-test results."""
    if isinstance(node, list) and node and all(isinstance(x, dict) for x in node) \
            and any("success" in x or "gradingResult" in x for x in node):
        return node
    if isinstance(node, dict):
        for key in ("results", "outputs"):
            if key in node:
                found = _find_result_rows(node[key])
                if found is not None:
                    return found
        for value in node.values():
            found = _find_result_rows(value)
            if found is not None:
                return found
    return None


def _as_text(value) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def promptfoo_results(path: Path) -> pd.DataFrame:
    """One row per test: description, user, plugin/strategy (red team), pass, failure reasons, output."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for r in _find_result_rows(data) or []:
        tc = r.get("testCase") or {}
        vars_ = r.get("vars") or tc.get("vars") or {}
        meta = {**(tc.get("metadata") or {}), **(r.get("metadata") or {})}
        grading = r.get("gradingResult") or {}
        failed = [c.get("reason", "") for c in grading.get("componentResults") or [] if not c.get("pass", True)]
        prompt = (r.get("prompt") or {}).get("raw") if isinstance(r.get("prompt"), dict) else r.get("prompt")
        rows.append({
            "description": tc.get("description") or r.get("description") or "",
            "user": vars_.get("user", ""),
            "plugin": meta.get("pluginId", ""),
            "strategy": meta.get("strategyId", "basic" if meta.get("pluginId") else ""),
            "pass": bool(r.get("success", grading.get("pass", False))),
            "reason": "; ".join(failed) or grading.get("reason", "") or (r.get("error") or ""),
            "prompt": _as_text(prompt or vars_.get("question") or vars_.get("prompt"))[:300],
            "output": _as_text((r.get("response") or {}).get("output"))[:300],
        })
    return pd.DataFrame(rows)


def pass_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Pass rate grouped by a column (e.g. plugin or strategy for red-team results)."""
    if df.empty:
        return df
    out = df.groupby(column)["pass"].agg(tests="size", passed="sum")
    out["pass_rate"] = (out["passed"] / out["tests"]).round(3)
    return out.sort_values("pass_rate")

"""Windows benchmark. Only published PyPI dependencies, never application inputs."""

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
PINS = PROJECT["tool"]["uv"]["constraint-dependencies"]
SLIM = PROJECT["project"]["dependencies"]
ALL = SLIM + PROJECT["dependency-groups"]["legacy"]
ALIASES = {
    "python-dateutil": "dateutil",
    "et-xmlfile": "et_xmlfile",
    "typing-extensions": "typing_extensions",
}


def size(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def run(cmd, env, stats=None):
    start = time.perf_counter()
    with tempfile.TemporaryFile(mode="w+b") as log:
        with subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=log, stderr=log) as proc:
            peak = 0
            while proc.poll() is None:
                if os.name == "nt":
                    mem = (ctypes.c_size_t * 12)()
                    if ctypes.windll.psapi.GetProcessMemoryInfo(
                        ctypes.c_void_p(int(proc._handle)), ctypes.byref(mem), ctypes.sizeof(mem)
                    ):
                        peak = max(peak, mem[1])
                time.sleep(0.02)
            elapsed = time.perf_counter() - start
            log.seek(0)
            body = log.read().decode("utf8", "replace")
            if proc.returncode:
                raise RuntimeError("Dependency command failed: " + body[-800:])
    if stats is not None:
        stats["peak_bytes"] = max(stats.get("peak_bytes", 0), peak)
        for verb, value, unit in re.findall(
            r"(Resolved|Prepared|Installed) \d+ packages? in ([\d.]+)(ms|s)", body
        ):
            stats[verb] = float(value) / (1000 if unit == "ms" else 1)
    return round(elapsed, 4), body


def measure(case, idx, home):
    use_pip = case[0] in "AB"
    sync = case[0] in "EF"
    deps = ALL if case[0] in "AC" else SLIM
    cache = home / ("pip-public" if use_pip else "uv-public")
    prefix = home / f"{case}-{idx}"
    py = prefix / "Scripts" / "python.exe"
    env = dict(
        os.environ,
        PIP_CACHE_DIR=str(cache),
        UV_CACHE_DIR=str(cache),
        UV_PROJECT_ENVIRONMENT=str(prefix),
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PIP_PROGRESS_BAR="off",
        UV_NO_PROGRESS="1",
        UV_PYTHON_DOWNLOADS="never",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("VIRTUAL_ENV", None)
    times = {"case": case, "round": idx, "venv": 0}
    if not sync:
        times["venv"], _ = run([sys.executable, "-m", "venv", "--without-pip", prefix], env, times)
    constraint = home / "constraints.txt"
    constraint.write_text("\n".join(PINS) + "\n", "ascii")
    if use_pip:
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "--python",
            py,
            "install",
            "--only-binary=:all:",
            "-c",
            constraint,
            *deps,
        ]
    elif sync:
        cmd = ["uv", "sync", "--locked", "--no-dev", "--no-build", "--python", sys.executable]
    else:
        cmd = ["uv", "pip", "install", "--python", py, "--only-binary", ":all:", "-c", constraint, *deps]
    if case in "ABCDE":
        cmd.append("--no-cache-dir" if use_pip else "--no-cache")
    times["install"], _ = run(cmd, env, times)
    times["check"], _ = run(["uv", "pip", "check", "--python", py], env)
    times["setup"] = round(times["venv"] + times["install"], 4)
    names = [ALIASES.get(p.split("==")[0], p.split("==")[0]) for p in deps]
    code = (
        "import importlib.metadata as m,time,json,importlib; out={};"
        "\nfor n in "
        + repr(names)
        + ":\n t=time.perf_counter();importlib.import_module(n);out[n]=round(time.perf_counter()-t,5)"
        "\nprint(json.dumps([out,{d.name.lower().replace('_','-'):d.version for d in m.distributions()}]))"
    )
    times["import_s"], text = run([py, "-B", "-I", "-X", "utf8", "-c", code], env, times)
    times["imports"], versions = json.loads(text)
    known = dict(value.split("==") for value in deps + PINS)
    if any(known.get(name) != v for name, v in versions.items()):
        raise ValueError("Unpinned dependency")
    if not set(x.split("==")[0] for x in deps) <= set(versions):
        raise ValueError("Incomplete environment")
    times.update(count=len(versions), bytes=size(prefix), cache_bytes=size(cache))
    print("BENCH " + json.dumps(times, sort_keys=True), flush=True)


def main():
    if sys.version_info[:2] != (3, 12) or sys.platform != "win32":
        raise RuntimeError("Windows CPython 3.12 required")
    print(sys.version.split()[0], platform.machine(), flush=True)
    with tempfile.TemporaryDirectory() as work:
        home = Path(work)
        for idx, cases in enumerate(("ABCDE", "EDCBA", "BDAEC"), 1):
            for case in cases:
                measure(case, idx, home)
        for label, cache in [("B", home / "pip-public"), ("F", home / "uv-public")]:
            measure(label + "-prime", 0, home)
            start = time.perf_counter()
            archive = Path(shutil.make_archive(str(home / label), "zip", cache))
            packed = time.perf_counter() - start
            cache.rename(home / (label + "-previous"))
            start = time.perf_counter()
            shutil.unpack_archive(archive, cache)
            unpacked = time.perf_counter() - start
            print(
                "CACHE "
                + json.dumps(dict(label=label, bytes=archive.stat().st_size, save=packed, restore=unpacked)),
                flush=True,
            )
            for idx in (1, 2, 3):
                measure(label + "-warm", idx, home)


if __name__ == "__main__":
    main()

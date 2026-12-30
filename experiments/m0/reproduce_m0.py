#!/usr/bin/env python3
"""Run the pinned upstream ctract CPU suite and four-control synthetic fit.

No solver modifications and no network access are required once source and
dependencies are available. Run with the selected environment's Python.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

PIN = "bb9e6a26bfb5b054dae73226f9deb46bb6fae858"
ORACLE = "eed4a5ff2695"
EXPECTED_CPU = 54
MAX_LOSS = 1e-5
MAX_ABS_ERROR = 0.01


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_manifest(repo):
    """Physics code, fixtures, tests, and dependency configuration, not caches."""
    roots = ("src", "tests", "examples", "oracle")
    files = [repo / "pyproject.toml"]
    for folder in roots:
        files += [
            p for p in (repo / folder).rglob("*")
            if p.is_file() and not any(part in {"__pycache__", ".pytest_cache", "target"} for part in p.parts)
            and not p.name.endswith(".pyc")
        ]
    hashes = {p.relative_to(repo).as_posix(): file_hash(p) for p in sorted(files)}
    text = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(text).hexdigest(), hashes


def text_or_none(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def verified_revision(repo, archive):
    if (repo / ".git").exists():
        value = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    elif archive:
        # Git writes a global pax comment with the commit ID when generating
        # archives. It is not a signature, but records the selected revision.
        import tarfile
        with tarfile.open(archive, "r:*") as stream:
            value = stream.pax_headers.get("comment")
            if not value:
                for member in stream:
                    value = member.pax_headers.get("comment")
                    if value:
                        break
    else:
        raise ValueError("An exported checkout needs --archive, or a full Git checkout is required")
    if value != PIN:
        raise ValueError(f"expected source {PIN}, got {value}")
    return value


def run(cmd, repo, env, log):
    """Run separately to measure Linux/macOS max RSS of that child."""
    print(f"Running {log.name}: {' '.join(cmd[1:])}", flush=True)
    start = time.monotonic()
    with log.open("w", encoding="utf-8") as file:
        proc = subprocess.Popen(cmd, cwd=repo, env=env, stdout=file, stderr=subprocess.STDOUT, text=True)
        if hasattr(os, "wait4"):
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            rss = usage.ru_maxrss / (1024 if sys.platform != "darwin" else 1024 ** 2)
        else:
            proc.wait()
            rss = None
    wall = time.monotonic() - start
    result = {"argv": [Path(cmd[0]).name, *cmd[1:]], "returncode": proc.returncode,
              "wall_seconds": round(wall, 3), "peak_rss_mib": round(rss, 3) if rss is not None else None,
              "log": log.name, "log_sha256": file_hash(log)}
    print(f"Finished {log.name}: status={proc.returncode}, wall={wall:.1f}s", flush=True)
    return result, log.read_text(encoding="utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    repo, out = args.repo.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rev = verified_revision(repo, args.archive)
    code_digest, manifest = source_manifest(repo)
    fixture = json.loads((repo / "tests/fixtures/fit.json").read_text())
    if fixture["revision"] != ORACLE:
        raise ValueError("fixture does not match pinned CHIMERA oracle")
    expected = fixture["expected"]
    import torch
    import numpy as np
    import pytest
    dependencies = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}
    cpu = text_or_none("/proc/cpuinfo")
    model = re.search(r"^model name\s*:\s*(.+)$", cpu or "", flags=re.M)
    env = dict(os.environ, PYTHONPATH=str(repo / "src"), PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    report = {
        "schema_version": 1,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "source": {"repository": "https://github.com/omair-kg/ctract", "commit": rev,
                   "source_manifest_sha256": code_digest, "archive_sha256": file_hash(args.archive) if args.archive else None,
                   "fixture_sha256": file_hash(repo / "tests/fixtures/fit.json"),
                   "oracle_commit_prefix": fixture["revision"],
                   "source_hash_kind": "sha256 of canonical JSON mapping relative paths to sha256 file hashes"},
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "machine": platform.machine(), "cpu_model": model.group(1) if model else platform.processor(),
                        "logical_cpu_count": os.cpu_count(), "affinity_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                        "cgroup_cpu_max": text_or_none("/sys/fs/cgroup/cpu.max"),
                        "cgroup_memory_max": text_or_none("/sys/fs/cgroup/memory.max"),
                        "torch": torch.__version__, "numpy": np.__version__, "pytest": pytest.__version__,
                        "torch_build": torch.__config__.show(), "cpu_only": True, "threads": 2,
                        "torch_cuda_available_in_parent_process": torch.cuda.is_available(),
                        "precision": "float64 in upstream synthetic fit; CPU suite uses upstream test precision",
                        "installed_distributions": dependencies},
        "gate": {"expected_cpu_tests_passed": EXPECTED_CPU, "max_fit_loss": MAX_LOSS,
                 "max_absolute_control_error": MAX_ABS_ERROR, "repeats": args.repeats,
                 "expected_parameters": expected, "coordinate_units": "fixture units, not normalized by arbitrary ranges"},
        "runs": [],
        "limitations": [
            "The Rust oracle was not regenerated: this reproduces the pinned upstream Python suite against the committed Rust-rendered fixtures.",
            "One known synthetic stationary source and three articulators plus source gain; no human speech recognition or general/global identifiability claim.",
            "CUDA is not evaluated. Peak RSS is child-process ru_maxrss, or null on platforms without wait4; wall time depends on hardware."
        ]
    }
    (out / "source_hashes.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    def snapshot():
        report["all_gates_pass"] = len(report["runs"]) == args.repeats and all(row.get("pass", False) for row in report["runs"])
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        (out / "m0_report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    for n in range(1, args.repeats + 1):
        row = {"trial": n, "pass": False}
        report["runs"].append(row)
        try:
            test, raw = run([sys.executable, "-m", "pytest", "-q", "-m", "not cuda"], repo, env, out / f"cpu_tests_{n}.log")
            counts = {kind: int(match.group(1)) if (match := re.search(rf"(\d+) {kind}\b", raw)) else 0
                      for kind in ("passed", "failed", "error", "skipped", "deselected")}
            test["counts"] = counts
            test["pass"] = test["returncode"] == 0 and counts["passed"] == EXPECTED_CPU and counts["failed"] == counts["skipped"] == counts["error"] == 0
            row["cpu_tests"] = test
            snapshot()
            fit, raw = run([sys.executable, "examples/fit_synthetic.py"], repo, env, out / f"synthetic_fit_{n}.log")
            match = re.search(r"Spectral loss:\s*(\S+)\s*->\s*(\S+)\s*(\{.*?\})", raw, flags=re.S)
            if fit["returncode"] == 0 and match is not None:
                initial, final = float(match.group(1)), float(match.group(2))
                values = json.loads(match.group(3))
                error = {k: abs(float(values[k]) - v) for k, v in expected.items()}
                valid = all(math.isfinite(v) for v in (initial, final, *values.values()))
                fit.update(initial_loss=initial if math.isfinite(initial) else None,
                           final_loss=final if math.isfinite(final) else None,
                           recovered_parameters=values if valid else None, absolute_errors=error if valid else None,
                           pass_gate=valid and final <= MAX_LOSS and max(error.values()) <= MAX_ABS_ERROR)
            else:
                fit["pass_gate"] = False
            row["synthetic_fit"] = fit
            row["pass"] = test["pass"] and fit["pass_gate"]
        finally:
            snapshot()
    print(json.dumps({"all_gates_pass": report["all_gates_pass"], "report": str(out / "m0_report.json")}, indent=2))
    return 0 if report["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

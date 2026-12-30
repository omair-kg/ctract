"""Run unchanged stationary.py in separate contiguous batch-aligned shards.

Partitioning must preserve all original 8-case L-BFGS batch compositions.
Each worker gets a local copy of observed spectra and reindexed ground truth,
but stationary.py does not read truth until it freezes its prediction file.
No shard outcomes are used to set fit parameters. Independent optimizer
batches do not share model parameters or optimization history.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import stationary as st


def ranges(count: int, workers: int):
    """Balanced contiguous shards of whole original batches."""
    if count < 1 or workers < 1:
        raise ValueError("count and workers must be positive")
    batches = math.ceil(count / st.BATCH)
    workers = min(workers, batches)
    per, extra = divmod(batches, workers)
    start = 0
    out = []
    for i in range(workers):
        # Put the smaller shards first, allowing the last partial batch.
        end = min(count, start + st.BATCH * (per + (i >= workers - extra)))
        out.append((start, end))
        start = end
    assert start == count and all(a % st.BATCH == 0 for a, _ in out)
    return out


def write_json(path: Path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def prepare_shards(indir: Path, workdir: Path, workers: int):
    observed = np.load(indir / "observed.npy", allow_pickle=False)
    truth = json.loads((indir / "truth.json").read_text())
    rows = truth["rows"]
    if len(observed) != len(rows) or [r["id"] for r in rows] != list(range(len(rows))):
        raise ValueError("bad original observation/truth ordering")
    if len({r["audio_sha256"] for r in rows}) != len(rows):
        raise ValueError("duplicate target audio")
    result = []
    workdir.mkdir(parents=True, exist_ok=True)
    for i, (start, end) in enumerate(ranges(len(rows), workers)):
        base = workdir / f"shard-{i:02d}"
        data, fit = base / "data", base / "fit"
        data.mkdir(parents=True, exist_ok=True)
        np.save(data / "observed.npy", observed[start:end], allow_pickle=False)
        write_json(data / "truth.json", {**truth, "rows": [{**r, "id": j} for j, r in enumerate(rows[start:end])]})
        result.append((start, end, data, fit))
    return truth, result


def combine(indir, truth, shards, out, elapsed):
    """Restore global IDs; verify local prediction joins and score provenance."""
    cases, preds, shard_meta = [], [], []
    observed = np.load(indir / "observed.npy", allow_pickle=False)
    invariant = {}
    common_fields = (
        "seed", "oracle_revision", "oracle_sha256", "source_sha256", "code_sha256",
        "torch", "numpy", "hardware", "thread_count", "grid_steps_per_dimension",
        "optimization_steps", "multi_starts", "bounds",
        "normalized_geometry_error_denominator", "gain_model", "phase_weight",
    )
    for start, end, data, fit in shards:
        rep = json.loads((fit / "report.json").read_text())
        pr = json.loads((fit / "predictions.json").read_text())
        local_truth = json.loads((data / "truth.json").read_text())
        local_observed = np.load(data / "observed.npy", allow_pickle=False)
        if not np.array_equal(local_observed, observed[start:end]):
            raise ValueError("shard spectra differ from originals")
        if (
            rep["observed_sha256"] != st.hashfile(data / "observed.npy")
            or rep["truth_sha256"] != st.hashfile(data / "truth.json")
            or rep["predictions_sha256"] != st.hashfile(fit / "predictions.json")
            or rep["code_sha256"] != st.hashfile(Path(st.__file__))
            or rep["targets"] != end - start
        ):
            raise ValueError("shard hash/count mismatch")
        if not invariant:
            invariant = {k: rep[k] for k in common_fields}
        elif any(rep[k] != v for k, v in invariant.items()):
            raise ValueError("shard fit config differs")
        if len(rep["cases"]) != len(pr) or len(pr) != end - start:
            raise ValueError("shard output count mismatch")
        for i, (p, r, local) in enumerate(zip(pr, rep["cases"], local_truth["rows"])):
            global_truth = truth["rows"][start+i]
            if p["id"] != i or r["id"] != i or local["id"] != i:
                raise ValueError("shard ID mismatch")
            if (
                r["audio_sha256"] != global_truth["audio_sha256"]
                or r["truth"] != global_truth["truth"] or r["truth"] != local["truth"]
                or p["selected"]["controls"] != r["predicted"]
            ):
                raise ValueError("shard truth or prediction mismatch")
            cases.append({**r, "id": start+i})
            preds.append({**p, "id": start+i})
        shard_meta.append({
            "start": start, "end_exclusive": end, "fit_s": rep["fit_s"],
            "observed_sha256": rep["observed_sha256"],
            "prediction_sha256": rep["predictions_sha256"],
        })
    if [r["id"] for r in cases] != list(range(len(truth["rows"]))):
        raise ValueError("global ordering mismatch")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "predictions.json", preds)
    def med(k):
        return float(np.median([r[k] for r in cases]))
    bounded = float(np.mean([r["finite_within_bounds"] for r in cases]))
    settled = float(np.mean([r["settled"] for r in cases]))
    n = len(cases)
    restricted_pass = bool(n>=st.COUNT and truth["seed"]==st.SEED and med("mean_geometry_error")<=.10 and bounded>=.90 and settled==1 and med("loss_reduction")>=.80)
    rep = {
        "scope": "Independent bounded stationary multisine Rust audio; fixed remaining anatomy/source, known aligned clock. Not moving speech, complete M3, or physiological validity.",
        **invariant,
        "targets": n, "observed_sha256": st.hashfile(indir / "observed.npy"),
        "truth_sha256": st.hashfile(indir / "truth.json"),
        "predictions_sha256": st.hashfile(out / "predictions.json"),
        "parallel_code_sha256": st.hashfile(Path(__file__)),
        "original_batch_size": st.BATCH, "shards": shard_meta,
        "generation_s": truth["generation_s"], "parallel_wall_s": elapsed,
        "aggregate_worker_fit_s": sum(r["fit_s"] for r in shard_meta),
        "median_mean_geometry_error": med("mean_geometry_error"),
        "median_loss_reduction": med("loss_reduction"), "fraction_finite_within_bounds": bounded,
        "fraction_settled": settled, "median_gain_absolute_error": med("gain_absolute_error"),
        "median_objective": med("objective"),
        "p90_mean_geometry_error": float(np.quantile([r["mean_geometry_error"] for r in cases], .9)),
        "restricted_stationary_gate_passed": restricted_pass, "M3_full_gate_passed": False,
        "cases": cases,
    }
    write_json(out / "report.json", rep)
    return rep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    truth, shards = prepare_shards(args.inputs, args.workdir, args.workers)
    started = time.perf_counter()
    print(f"Frozen batch-aligned shards: {[(a,b) for a,b,_,_ in shards]}", flush=True)
    tasks = []
    for start, end, data, fit in shards:
        log = (data.parent / "fit.log").open("w")
        cmd = [sys.executable, str(Path(st.__file__).resolve()), "fit", "--inputs", str(data),
               "--out", str(fit), "--threads", str(args.threads)]
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": str(args.threads)}
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        tasks.append((proc, log, start, end))
    fail = False
    try:
        for proc, log, start, end in tasks:
            code = proc.wait()
            log.close()
            print(f"Shard [{start}:{end}) exited {code}", flush=True)
            fail |= code != 0
    finally:
        for proc, log, _, _ in tasks:
            if proc.poll() is None:
                proc.terminate()
            if not log.closed:
                log.close()
    if fail:
        raise RuntimeError("shard failed, inspect logs; no aggregate gate reported")
    report = combine(args.inputs, truth, shards, args.out, time.perf_counter() - started)
    print(json.dumps({k:v for k,v in report.items() if k != "cases"}, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Publish measured aggregate results and compact synthetic case records.

Additional diagnostics are descriptive; they are not new gate thresholds.
Raw waveforms, complex spectra, manifests and all-start fits stay local.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

import stationary as st


def describe(values):
    a = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(a)),
        "p90": float(np.quantile(a, .9)),
        "max": float(a.max()),
    }


def diagnostics(report, predictions):
    cases = report["cases"]
    if [r["id"] for r in cases] != [p["id"] for p in predictions]:
        raise ValueError("case/prediction ordering mismatch")
    if len(cases) != report["targets"]:
        raise ValueError("wrong number of cases")
    errors = np.array([r["geometry_range_normalized_abs_error"] for r in cases])
    mean_error = np.array([r["mean_geometry_error"] for r in cases])
    reduction = np.array([r["loss_reduction"] for r in cases])
    # Post-hoc diagnostic only: a different start yielding a nearby residual
    # (absolute + relative tolerance) but a discrepant pose. This is not a
    # proof of global non-identifiability, nor a criterion used for selection.
    near = []
    for case, p in zip(cases, predictions):
        selected = p["selected"]
        if selected["controls"] != case["predicted"]:
            raise ValueError("selected prediction differs from score")
        if selected["objective"] != min(x["objective"] for x in p["all_starts"]):
            raise ValueError("start was not selected by lowest acoustic objective")
        for alt in p["all_starts"]:
            if alt["start"] == selected["start"]:
                continue
            distance = np.abs(np.asarray(alt["controls"][:3]) - np.asarray(selected["controls"][:3])) / st.RANGE
            if alt["objective"] <= selected["objective"] * 1.05 + 1e-4 and distance.max() >= .05:
                near.append(case["id"])
                break
    return {
        "scope": "Exploratory diagnostics only; not additional pass criteria. No human data.",
        "per_control_global_range_normalized_absolute_error": {
            name: describe(errors[:,i]) for i,name in enumerate(st.NAMES[:3])
        },
        "per_case_mean_global_range_normalized_error": describe(mean_error),
        "per_case_max_control_normalized_error": describe(errors.max(axis=1)),
        "gain_absolute_error": describe([r["gain_absolute_error"] for r in cases]),
        "settling_relative_difference": describe([r["settling_relative_difference"] for r in cases]),
        "objective": describe([r["objective"] for r in cases]),
        "count_mean_geometry_error_at_most_0_05": int((mean_error <= .05).sum()),
        "count_mean_geometry_error_at_most_0_10": int((mean_error <= .10).sum()),
        "count_loss_reduction_at_least_0_80_but_geometry_error_above_0_10": int(((reduction >= .8) & (mean_error > .10)).sum()),
        "selected_start_counts": {str(k):v for k,v in sorted(collections.Counter(r["start"] for r in cases).items())},
        "near_residual_different_start_diagnostic": {
            "rule": "alternate objective <= 1.05*selected + 1e-4 and max global-range normalized control separation >= 0.05",
            "case_count": len(near), "ids": near,
        },
        "worst_five_case_ids_by_mean_geometry_error": [r["id"] for r in sorted(cases,key=lambda r:r["mean_geometry_error"],reverse=True)[:5]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    rp, pp = a.fit/"report.json", a.fit/"predictions.json"
    report = json.loads(rp.read_text())
    predictions = json.loads(pp.read_text())
    if report["predictions_sha256"] != st.hashfile(pp):
        raise ValueError("prediction hash mismatch")
    diag = diagnostics(report, predictions)
    a.out.mkdir(parents=True, exist_ok=True)
    cases = a.out/"cases.jsonl"
    cases.write_text("".join(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n" for r in report["cases"]))
    summary = {k:v for k,v in report.items() if k != "cases"}
    summary.update({
        "original_full_report_sha256": st.hashfile(rp),
        "cases_jsonl_sha256": st.hashfile(cases),
        "summarize_code_sha256": st.hashfile(Path(__file__)),
        "descriptive_diagnostics": diag,
    })
    (a.out/"results.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    main()

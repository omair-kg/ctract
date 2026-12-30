"""Audit whether a recognizer hears literal substitutions, not canonical prompts.

Scorer-only; never export expected phones to model input. The R/W contrast
coverage gate does not imply enough *changed* pronunciations. This companion
audit reports those separately before any test-set prediction is inspected.
"""
from __future__ import annotations
import argparse
import collections
import json
import random
import math
from pathlib import Path
import benchmark as b
from prepare import annotation_label

DIRECTIONS=(("ɹ","w"),("w","ɹ"))
# Coverage safeguards, not power calculations or model success thresholds.
MIN_EDIT_TOKENS=30
MIN_EDIT_SPEAKERS=5

def evidence(rows, registry):
    if any(r["split"]!="test" or registry[r["corpus"]]["annotation"]!="manual_literal" for r in rows):
        raise ValueError("literal audit requires exclusively manually annotated test rows")
    groups=collections.defaultdict(list)
    observed=collections.defaultdict(list)
    statuses=collections.Counter()
    for r in rows:
        if r["task"]!="contrast":continue
        actual=r["phones"][0]
        if "raw_label" not in r or "expected_phones" not in r:raise ValueError("manual contrast requires raw and expected labels")
        tag=annotation_label(r["raw_label"])
        expected=b.phones(r["expected_phones"])
        if tag["heard"]!=actual or expected!=([tag["expected"]] if tag["expected"]!=b.SIL else []):
            raise ValueError("raw annotation contradicts manifest")
        if actual==b.UNKNOWN or tag["expected"]==b.UNKNOWN:
            statuses["unresolved"]+=1
            continue
        observed[actual].append(r)
        if tag["edit"]=="s" and tag["expected"]!=actual:
            statuses["substituted"]+=1
            groups[(tag["expected"],actual)].append(r)
        elif tag["edit"]=="none" and tag["expected"]==actual:
            statuses["unchanged"]+=1
        else:statuses["other_edit"]+=1
    return groups,observed,statuses

def counts(rows):
    return {"tokens":len(rows),"speakers":len({b.subject(r) for r in rows})}

def sequence_counts(rows):
    c=counts(rows)
    return {"utterances":c["tokens"],"speakers":c["speakers"]}

def changed_score(rows, mapping, expected, actual, threshold):
    c=collections.Counter()
    clusters=collections.defaultdict(collections.Counter)
    for r in rows:
        p=mapping[r["id"]]
        predicted=b.phones(p["phones"])[0]
        if threshold and p["confidence"]<threshold:predicted=b.UNKNOWN
        key=("heard" if predicted==actual else "canonical" if predicted==expected else
             "abstention" if predicted==b.UNKNOWN else "other")
        c[key]+=1
        clusters[b.subject(r)][key]+=1
    n=len(rows)
    ci=None
    if n>=MIN_EDIT_TOKENS and len(clusters)>=MIN_EDIT_SPEAKERS:
        values=list(clusters.values()); rng=random.Random(2026); draws=[]
        for _ in range(1000):
            res=collections.Counter()
            for k in rng.choices(values,k=len(values)):res.update(k)
            draws.append(res["heard"]/sum(res.values()))
        draws.sort()
        def quantile(p):
            x=p*(len(draws)-1); lo=math.floor(x);hi=math.ceil(x)
            return draws[lo]+(x-lo)*(draws[hi]-draws[lo])
        ci=[quantile(.025),quantile(.975)]
    return {**counts(rows),"heard":c["heard"],"canonical_reversion":c["canonical"],
            "abstention":c["abstention"],"other":c["other"],
            "heard_rate":c["heard"]/n if n else None,"canonical_reversion_rate":c["canonical"]/n if n else None,
            "canonical_oracle_heard_rate":0.0 if n else None,"heard_rate_speaker_bootstrap_ci95":ci}

def audit(rows,registry,predictions=None,threshold=0.0):
    groups,observed,statuses=evidence(rows,registry)
    scores={}
    for expected,actual in sorted(set(groups)|set(DIRECTIONS)):
        rs=groups[(expected,actual)]
        cell=counts(rs)
        cell["coverage_minimum_met"]=cell["tokens"]>=MIN_EDIT_TOKENS and cell["speakers"]>=MIN_EDIT_SPEAKERS
        scores[f"{expected}→{actual}"]=cell
    broad={p:counts(observed[p]) for p in b.PRIMARY}
    broad_ok=all(c["tokens"]>=200 and c["speakers"]>=20 for c in broad.values())
    result={"scope":"Manual contrast substitution audit; counts do not prove accuracy",
            "observed_primary":broad,"contrast_annotation_status":dict(statuses),"substitutions":scores,
            "broad_coverage_each_class_met":broad_ok,
            "bidirectional_edit_coverage_met":all(scores[f"{x}→{y}"]["coverage_minimum_met"] for x,y in DIRECTIONS),
            "coverage_policy":{"per_observed_class_tokens":200,"per_observed_class_speakers":20,
                               "per_directed_edit_tokens":MIN_EDIT_TOKENS,"per_directed_edit_speakers":MIN_EDIT_SPEAKERS},
            "resolved_sequence_coverage":sequence_counts([r for r in rows if r["task"]=="sequence" and b.UNKNOWN not in r["phones"]]),
            "unresolved_sequence_coverage":sequence_counts([r for r in rows if r["task"]=="sequence" and b.UNKNOWN in r["phones"]])}
    if predictions is None:return result
    result["overall"]=b.metric(rows,predictions,threshold)
    mapping={p["id"]:p for p in predictions}
    for expected,actual in sorted(set(groups)|set(DIRECTIONS)):
        scores[f"{expected}→{actual}"]["score"]=changed_score(groups[(expected,actual)],mapping,expected,actual,threshold)
    # Sequence unknown refs reflect annotator uncertainty, not a recognizer
    # success. Fully resolved utterances provide a sensitivity metric, not a
    # replacement for the all-utterance score. Never filter on predictions.
    seq=[r for r in rows if r["task"]=="sequence"]
    ok=[r for r in seq if b.UNKNOWN not in r["phones"]]
    result["sequence_sensitivity"]={
        "all_reference_phones":sum(len(r["phones"]) for r in seq),
        "unresolved_reference_phones":sum(r["phones"].count(b.UNKNOWN) for r in seq),
        "resolved_only":b.metric(ok,[mapping[r["id"]] for r in ok],threshold)["sequence"] if ok else None,
        "predicted_abstention_tokens":sum(mapping[r["id"]]["phones"].count(b.UNKNOWN) for r in seq),
        "note":"All-utterance PER may count unknown/unknown as a match; resolved-only PER and unresolved counts must be reported together."}
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","registry","out"):parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--predictions",type=Path)
    parser.add_argument("--threshold",type=float,default=0)
    parser.add_argument("--task",choices=["contrast","sequence"])
    args=parser.parse_args()
    registry=json.loads(args.registry.read_text())
    rows=b.validate(b.read_jsonl(args.manifest),registry)
    if args.task:rows=[r for r in rows if r["task"]==args.task]
    if not rows:raise ValueError("no matching rows")
    preds=list(b.read_jsonl(args.predictions)) if args.predictions else None
    outcome=audit(rows,registry,preds,args.threshold)
    outcome.update(manifest_sha256=b.sha256(args.manifest),registry_sha256=b.sha256(args.registry),
                   prediction_sha256=b.sha256(args.predictions) if args.predictions else None,
                   threshold=args.threshold,task=args.task)
    b.write_json(args.out,outcome)
    print(json.dumps(outcome,ensure_ascii=False,indent=2))
if __name__=="__main__":main()

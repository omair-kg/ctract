"""Reproducible, phonetic-first benchmark. No recognizer, solver, or lexicon.
Run: python experiments/phoneme_bench/benchmark.py --help
Python 3.11+ standard library only for manifest validation and scoring.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import gzip
import hashlib
import json
import math
import platform
import random
import re
import statistics
import unicodedata
import wave
from pathlib import Path
from typing import Iterable

SCHEMA = 1
SPLITS = {"train", "development", "test"}
PRIMARY = ("ɹ", "w")
UNKNOWN = "<unk>"
SIL = "<sil>"
AFFRICATES = {"tʃ": "t͡ʃ", "dʒ": "d͡ʒ", "t͜ʃ": "t͡ʃ", "d͜ʒ": "d͡ʒ"}
# Deliberately broad English inventory; no word/dictionary lookup. Add inventory
# version on future extensions; unsupported literal phones must be audited.
IPA = set("p b t d k ɡ f v θ ð s z ʃ ʒ h m n ŋ l ɹ w j ɾ ʔ ʍ ɫ ʋ ɽ r ɻ x ç ɣ ɦ ɬ ɮ i ɪ e ɛ æ ɑ ɒ ɔ o ʊ u ʌ ə ɚ ɝ ɜ ɐ ɨ ʉ ɘ ɵ y ø œ ɞ ɤ ɯ ʏ ɶ ɪə eə ʊə eɪ aɪ aʊ ɔɪ oʊ əʊ t͡ʃ d͡ʒ".split())
ARPABET = dict(zip(
    "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH AX AXR DX Q EL EM EN NX".split(),
    "ɑ æ ʌ ɔ aʊ aɪ b t͡ʃ d ð ɛ ɝ eɪ f ɡ h ɪ i d͡ʒ k l m n ŋ oʊ ɔɪ p ɹ s ʃ t θ ʊ u v w j z ʒ ə ɚ ɾ ʔ l m n n".split()
))
# Lexical stress is not part of this broad phone task. The AH/ER unstressed
# mappings are explicit; fine deviations are recorded separately by adapters.
def arpabet_phone(raw: str) -> str:
    s = raw.strip().upper().rstrip("*")
    if s in {"SIL", "SP", "PAU", "H#", ""}: return SIL
    if s in {"ERR", "SPN", "UNK", "NSN"}: return UNKNOWN
    if s == "AH0": return "ə"
    if s == "ER0": return "ɚ"
    base = re.sub(r"[012]$", "", s)
    if base not in ARPABET: raise ValueError(f"unmapped ARPAbet token: {raw!r}")
    return ARPABET[base]

def normalize_phone(raw: str) -> str:
    if not isinstance(raw, str) or not raw.strip(): raise ValueError("empty/non-string phone")
    p = unicodedata.normalize("NFC", raw.strip().replace("g", "ɡ"))
    if p in {UNKNOWN, SIL}: return p
    # Strip stress and syllable delimiters only; preserve length and diacritics
    # by rejecting unsupported tokens, never silently normalising them away.
    p = p.replace("ˈ", "").replace("ˌ", "").replace(".", "")
    p = AFFRICATES.get(p, p)
    if p not in IPA: raise ValueError(f"unsupported phone {raw!r}; update declared inventory or map explicitly")
    return p

def tokenize_ipa(text: str) -> list[str]:
    """Accept whitespace-separated IPA phones only; no ambiguous segmentation.
    'tʃ eɪ' is two phones. 't ʃ eɪ' is three. Concatenated words are refused.
    """
    return [normalize_phone(x) for x in text.split()]

def phones(value) -> list[str]:
    if not isinstance(value, list): raise ValueError("phones must be a list of explicit IPA tokens")
    return [normalize_phone(p) for p in value]

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()

def read_jsonl(path: Path):
    with Path(path).open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try: yield json.loads(line)
                except json.JSONDecodeError as e: raise ValueError(f"{path}:{i}: {e}") from e

def write_jsonl(path: Path, rows: Iterable[dict]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",",":"))+"\n")

def write_json(path: Path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)+"\n", encoding="utf-8")

def duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() < 1 or w.getframerate() <= 0 or w.getnframes() <= 0: raise ValueError(f"empty wav: {path}")
        return w.getnframes() / w.getframerate()

def finite_number(x) -> bool:
    return type(x) in (float, int) and math.isfinite(x)

def path_in(root, rel):
    if not isinstance(rel, str) or Path(rel).is_absolute(): raise ValueError("audio_path must be relative")
    root = Path(root).resolve()
    p = (root / rel).resolve()
    if not p.is_relative_to(root): raise ValueError(f"audio_path leaves root: {rel}")
    return p

def subject(row):
    # Corpus names are part of speaker identity. Unknown cross-corpus overlaps
    # are not claimed absent; actual duplicate audio hashes are caught.
    return (row["corpus"], row["speaker_id"])

def validate(rows, corpus_registry, audio_root=None, verify_audio=False):
    """Reject leakage and malformed labels. Return normalized rows.
    Test-grade provenance is required only for human test claims, not for
    synthetic smoke fixtures. Never send references to a model.
    """
    if not isinstance(corpus_registry, dict) or not corpus_registry: raise ValueError("empty corpus registry")
    if verify_audio and audio_root is None: raise ValueError("--verify-audio requires --audio-root")
    seen_ids, speakers, recordings, hashes, audio_cache, identity = set(), {}, {}, {}, {}, {}
    clean=[]
    for row in rows:
        if not isinstance(row, dict): raise ValueError("row must be a JSON object")
        if row.get("schema") != SCHEMA: raise ValueError("unsupported schema")
        for key in ("id","corpus","speaker_id","recording_id","session_id","audio_path","sha256","split","task"):
            if not isinstance(row.get(key),str) or not row[key]: raise ValueError(f"{row.get('id')}: missing {key}")
        id=row["id"]
        if id in seen_ids: raise ValueError(f"duplicate id {id}")
        seen_ids.add(id)
        cid=row["corpus"]; split=row["split"]; task=row["task"]
        if cid not in corpus_registry or split not in SPLITS or task not in {"contrast","sequence"}: raise ValueError(f"{id}: bad corpus/split/task")
        meta=corpus_registry[cid]
        if any(not isinstance(meta.get(k),str) or not meta[k] for k in ("version","source","license","annotation")): raise ValueError(f"{cid}: incomplete provenance")
        if meta["annotation"] not in {"synthetic_known","forced_alignment","manual_literal"}: raise ValueError(f"{cid}: invalid annotation provenance")
        if meta["annotation"]=="forced_alignment" and split=="test": raise ValueError("forced-aligned labels not eligible for confirmatory real test")
        if not re.fullmatch(r"[a-f0-9]{64}",row["sha256"]): raise ValueError(f"{id}: invalid audio hash")
        if not finite_number(row.get("duration_s")) or row["duration_s"]<=0: raise ValueError(f"{id}: invalid duration")
        a,b=row.get("start_s"),row.get("end_s")
        if not (finite_number(a) and finite_number(b) and 0<=a<b<=row["duration_s"]+1e-6): raise ValueError(f"{id}: invalid interval")
        ref=phones(row.get("phones"))
        if SIL in ref: raise ValueError(f"{id}: silence must be excluded from references")
        if task=="contrast" and len(ref)!=1: raise ValueError(f"{id}: contrast needs exactly one phone")
        if task=="sequence" and (a!=0 or abs(b-row["duration_s"])>1e-6): raise ValueError(f"{id}: sequence must include full clip")
        if row.get("expected_phones") is not None: phones(row["expected_phones"])
        rk=(cid,row["recording_id"])
        v=(row["speaker_id"],row["session_id"],row["audio_path"],row["sha256"],row["duration_s"])
        if rk in identity and identity[rk]!=v: raise ValueError(f"inconsistent recording identity {rk}")
        identity[rk]=v
        for namespace,key in [(speakers,subject(row)),(recordings,(cid,row["recording_id"])),(hashes,row["sha256"])]:
            if key in namespace and namespace[key]!=split: raise ValueError(f"split leakage for {key}")
            namespace[key]=split
        if audio_root is not None:
            p=path_in(audio_root,row["audio_path"])
            if verify_audio:
                if p not in audio_cache: audio_cache[p]=(sha256(p),duration(p))
                digest,d=audio_cache[p]
                if digest!=row["sha256"] or abs(d-row["duration_s"])>1e-5: raise ValueError(f"{id}: audio hash/duration mismatch")
        else: path_in(".",row["audio_path"])
        clean.append({**row,"phones":ref})
    if not clean: raise ValueError("empty manifest")
    return clean

def summarize(rows, sources):
    groups=collections.defaultdict(list)
    for r in rows: groups[(r["corpus"],r["split"],r["task"])].append(r)
    out={}
    for (cid,s,t),rs in sorted(groups.items()):
        counts=collections.Counter(p for r in rs for p in r["phones"]); n=len({subject(r) for r in rs})
        threshold = t=="contrast" and sources[cid]["annotation"]=="manual_literal" and s=="test" and n>=20 and all(counts[p]>=200 for p in PRIMARY)
        out[f"{cid}/{s}/{t}"]={"examples":len(rs),"speakers":n,"phones":dict(counts),"confirmatory_minimum_met":threshold}
    return out

def inference_inputs(rows):
    # For sequence tests, no boundaries, reference phones, expected phones,
    # speaker labels, or corpus label are passed. Contrast is oracle-bounded by
    # task definition, and never presented as unrestricted recognition.
    for r in rows:
        out={"id":r["id"],"audio_path":r["audio_path"]}
        if r["task"]=="contrast": out.update(start_s=r["start_s"],end_s=r["end_s"])
        yield out

def edit_counts(ref, pred):
    """Deterministic Levenshtein counts; ties prefer substitution, deletion,
    insertion. Equal-cost edit decompositions can differ; total PER cannot.
    """
    n,m=len(ref),len(pred)
    dp=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0]=i
    for j in range(m+1): dp[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1):
            dp[i][j]=min(dp[i-1][j-1]+(ref[i-1]!=pred[j-1]),dp[i-1][j]+1,dp[i][j-1]+1)
    i,j=n,m;s=d=ins=0
    while i or j:
        if i and j and ref[i-1]==pred[j-1] and dp[i][j]==dp[i-1][j-1]: i-=1;j-=1
        elif i and j and dp[i][j]==dp[i-1][j-1]+1:s+=1;i-=1;j-=1
        elif i and dp[i][j]==dp[i-1][j]+1:d+=1;i-=1
        else:ins+=1;j-=1
    return {"substitutions":s,"deletions":d,"insertions":ins,"reference_phones":n}

def metric(rows, predictions, confidence_threshold=0):
    if not finite_number(confidence_threshold) or not 0<=confidence_threshold<=1: raise ValueError("invalid confidence threshold")
    byid={}
    for p in predictions:
        if p.get("id") in byid:raise ValueError(f"duplicate prediction {p.get('id')}")
        pp=phones(p.get("phones"))
        if SIL in pp: raise ValueError("silence is not a predicted phone")
        c=p.get("confidence")
        if c is not None and (not finite_number(c) or not 0<=c<=1):raise ValueError("invalid confidence")
        if confidence_threshold>0 and c is None:raise ValueError("confidence required for threshold evaluation")
        byid[p["id"]]=(pp,c)
    if {r["id"] for r in rows}!=set(byid):raise ValueError("prediction IDs do not exactly match selected manifest")
    cm=collections.defaultdict(collections.Counter); ec=collections.Counter()
    covered=correct_covered=contrast_n=negatives=fa=unknown_refs=ambiguous=0
    for r in rows:
        pred,confidence=byid[r["id"]]
        ref=r["phones"]
        if r["task"]=="contrast":
            if len(pred)!=1:raise ValueError("contrast prediction must be exactly one phone or <unk>")
            a,b=ref[0],pred[0]
            if confidence is not None and confidence<confidence_threshold:b=UNKNOWN
            contrast_n+=1;cm[a][b]+=1
            if b!=UNKNOWN:covered+=1;correct_covered+=a==b
            if a not in PRIMARY:
                if r.get("negative_eligible",True): negatives+=1;fa+=b in PRIMARY
                else: ambiguous+=1
        else:
            if confidence is not None and confidence<confidence_threshold: pred=[UNKNOWN]
            ec.update(edit_counts(ref,pred));unknown_refs+=ref.count(UNKNOWN)
    recalls={p:cm[p][p]/sum(cm[p].values()) if sum(cm[p].values()) else None for p in PRIMARY}
    balanced=statistics.mean(recalls.values()) if all(x is not None for x in recalls.values()) else None
    denominator=ec["reference_phones"]
    peru=sum(ec[k] for k in ("substitutions","deletions","insertions"))
    return {"contrast":{"n":contrast_n,"confusion":{k:dict(v) for k,v in sorted(cm.items())},"recall":recalls,"balanced_accuracy":balanced,
                        "negatives":negatives,"ambiguous_reference_segments":ambiguous,"false_accept_rate":fa/negatives if negatives else None,
                        "coverage":covered/contrast_n if contrast_n else None,"selective_accuracy":correct_covered/covered if covered else None},
            "sequence":{"n":sum(r["task"]=="sequence" for r in rows),**{k:ec[k] for k in ("substitutions","deletions","insertions","reference_phones")},
                        "unknown_reference_phones":unknown_refs,"phone_error_rate":peru/denominator if denominator else None}}

def paired_bootstrap(rows, before, after, *, seed=2026, iterations=1000, field="balanced_accuracy"):
    """Speaker-cluster paired bootstrap, fixed seed, skips samples missing a
    primary class. Duplicate cluster draws use unique per-draw row IDs.
    Positive improvement means better (PER: lower is better).
    """
    if iterations<1:raise ValueError("iterations must be positive")
    group="contrast" if field=="balanced_accuracy" else "sequence"
    if field not in {"balanced_accuracy","phone_error_rate"}:raise ValueError("unsupported paired metric")
    for p in (before,after): metric(rows,p) # exact ID check even if cluster not sampled
    before={p["id"]:p for p in before};after={p["id"]:p for p in after}
    clusters=collections.defaultdict(list)
    for r in rows:clusters[subject(r)].append(r)
    keys=sorted(clusters)
    rng=random.Random(seed);deltas=[]
    def delta(rs,ps,qs):
        a,b=metric(rs,ps)[group][field],metric(rs,qs)[group][field]
        return None if a is None or b is None else (b-a if field=="balanced_accuracy" else a-b)
    point=delta(rows,list(before.values()),list(after.values()))
    for _ in range(iterations):
        rs=[];ps=[];qs=[]
        for i,k in enumerate(rng.choices(keys,k=len(keys))):
            for r in clusters[k]:
                id=f"{i}:{r['id']}";rs.append({**r,"id":id});ps.append({**before[r["id"]],"id":id});qs.append({**after[r["id"]],"id":id})
        d=delta(rs,ps,qs)
        if d is not None:deltas.append(d)
    deltas.sort()
    def quantile(p):
        if not deltas:return None
        i=p*(len(deltas)-1);j=math.floor(i);k=math.ceil(i)
        return deltas[j]+(i-j)*(deltas[k]-deltas[j])
    return {"metric":field,"improvement":point,"ci95":[quantile(.025),quantile(.975)],"speakers":len(keys),"iterations":iterations,"valid_draws":len(deltas),"seed":seed}

def evidence_config(config, manifest, registry, predictions):
    for k in ("code_revision","model_revision","seed","hardware","inference_mode"):
        if k not in config: raise ValueError(f"experiment config missing {k}")
    return {"schema":SCHEMA,"config":config,"manifest_sha256":sha256(manifest),"registry_sha256":sha256(registry),"predictions_sha256":sha256(predictions),
            "python":platform.python_version(),"platform":platform.platform()}

def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    subs=cli.add_subparsers(dest="command",required=True)
    for name in ("validate","inputs","score","compare"):
        q=subs.add_parser(name);q.add_argument("--manifest",type=Path,required=True);q.add_argument("--registry",type=Path,required=True);q.add_argument("--audio-root",type=Path);q.add_argument("--verify-audio",action="store_true")
        q.add_argument("--split",choices=sorted(SPLITS));q.add_argument("--task",choices=["contrast","sequence"]);q.add_argument("--corpus")
        if name!="validate":q.add_argument("--out",type=Path,required=True)
        if name=="score":
            q.add_argument("--predictions",type=Path,required=True);q.add_argument("--config",type=Path,required=True);q.add_argument("--threshold",type=float,default=0)
        if name=="compare":
            q.add_argument("--before",type=Path,required=True);q.add_argument("--after",type=Path,required=True);q.add_argument("--iterations",type=int,default=1000);q.add_argument("--seed",type=int,default=2026);q.add_argument("--field",choices=["balanced_accuracy","phone_error_rate"],default="balanced_accuracy")
    args=cli.parse_args(argv);registry=json.loads(args.registry.read_text());rows=validate(read_jsonl(args.manifest),registry,args.audio_root,args.verify_audio)
    rows=[r for r in rows if (not args.split or r["split"]==args.split) and (not args.task or r["task"]==args.task) and (not args.corpus or r["corpus"]==args.corpus)]
    if not rows:raise ValueError("no rows match filters")
    if args.command=="validate":print(json.dumps(summarize(rows,registry),ensure_ascii=False,indent=2));return
    if args.command=="inputs":write_jsonl(args.out,inference_inputs(rows));return
    if args.command=="score":
        result=evidence_config(json.loads(args.config.read_text()),args.manifest,args.registry,args.predictions)
        result["selection"]={"split":args.split,"task":args.task,"corpus":args.corpus,"confidence_threshold":args.threshold}
        result["metrics"]=metric(rows,list(read_jsonl(args.predictions)),args.threshold)
    else:
        result=paired_bootstrap(rows,list(read_jsonl(args.before)),list(read_jsonl(args.after)),seed=args.seed,iterations=args.iterations,field=args.field)
        result.update(manifest_sha256=sha256(args.manifest),registry_sha256=sha256(args.registry),before_sha256=sha256(args.before),after_sha256=sha256(args.after),selection={"split":args.split,"task":args.task,"corpus":args.corpus})
    write_json(args.out,result);print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":main()

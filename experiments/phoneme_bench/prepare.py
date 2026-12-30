"""Corpus importers for TSP development, manually labelled L2-ARCTIC, and
a small synthetic smoke set. Audio stays local; only metadata is written.
No download/sign-in, transcript generation, or evaluator labels in inputs.
"""
from __future__ import annotations
import argparse
import collections
import gzip
import hashlib
import json
import re
import subprocess
from pathlib import Path
from benchmark import SCHEMA, SIL, UNKNOWN, arpabet_phone, duration, sha256, write_jsonl, write_json, validate, summarize

def annotation_label(raw):
    """L2-ARCTIC manual phones tier: canonical, perceived, edit tag.
    The heard phone wins, even for substitutions; * notes broad deviation,
    not a spelling correction. Unresolved 'err' is unknown, and silence
    (including deleted expected phone) contributes no observed phone.
    """
    parts=[p.strip() for p in raw.split(",")]
    if len(parts)==1:
        return {"expected":arpabet_phone(parts[0]),"heard":arpabet_phone(parts[0]),"edit":"none","raw":raw,"deviation":parts[0].endswith("*")}
    if len(parts)!=3 or parts[2].lower() not in ("s","a","d"):raise ValueError(f"unrecognised manual annotation {raw!r}")
    expected,heard,kind=parts
    e,h=arpabet_phone(expected),arpabet_phone(heard)
    if kind.lower()=="a" and e!=SIL:raise ValueError(f"invalid addition {raw}")
    if kind.lower()=="d" and h!=SIL:raise ValueError(f"invalid deletion {raw}")
    return {"expected":e,"heard":h,"edit":kind.lower(),"raw":raw,"deviation":heard.endswith("*")}

def textgrid(path):
    """Parse Praat long-form TextGrid IntervalTier (explicit line labels).
    Fail on unsupported format instead of silently constructing incorrect labels.
    """
    data=Path(path).read_bytes()
    body=data.decode("utf-16" if data.startswith((b"\xff\xfe",b"\xfe\xff")) else "utf-8-sig")
    if "item []:" not in body:raise ValueError(f"unsupported short or malformed TextGrid {path}")
    tiers={}
    for part in re.split(r"(?m)^\s*item \[\d+\]:\s*$",body)[1:]:
        cls=re.search(r'(?m)^\s*class\s*=\s*"([^"]+)"\s*$',part)
        name=re.search(r'(?m)^\s*name\s*=\s*"([^"]+)"\s*$',part)
        if not(cls and name) or cls.group(1)!="IntervalTier":continue
        intervals=[]
        for section in re.split(r"(?m)^\s*intervals \[\d+\]:\s*$",part)[1:]:
            a=re.search(r"(?m)^\s*xmin\s*=\s*([\d.eE+-]+)",section)
            b=re.search(r"(?m)^\s*xmax\s*=\s*([\d.eE+-]+)",section)
            q=re.search(r'(?m)^\s*text\s*=\s*"((?:[^"]|"")*)"\s*$',section)
            if not(a and b and q):raise ValueError(f"bad interval in {path}")
            a,b=float(a.group(1)),float(b.group(1)); label=q.group(1).replace('""','"')
            if a<0 or b<a or (intervals and a<intervals[-1][1]-1e-6):raise ValueError(f"unordered interval in {path}")
            intervals.append((a,b,label))
        if not intervals:raise ValueError(f"no intervals in tier {name.group(1)}")
        tiers[name.group(1).lower()]=intervals
    if "phones" not in tiers:raise ValueError(f"no phones tier in {path}")
    return tiers

def get_audio(path,root,cache):
    path=Path(path).resolve();root=Path(root).resolve()
    if not path.is_relative_to(root):raise ValueError("audio outside chosen root")
    if path not in cache:cache[path]=(sha256(path),duration(path))
    h,d=cache[path]
    return {"audio_path":path.relative_to(root).as_posix(),"sha256":h,"duration_s":d}

def row(*,cid,speaker,recording,split,audio,task,start,end,ident,ref,extra=None):
    if end>audio["duration_s"] and end-audio["duration_s"]<=.02:end=audio["duration_s"] # published alignments rounded to ms
    return {"schema":SCHEMA,"id":ident,"corpus":cid,"speaker_id":speaker,"recording_id":recording,"session_id":speaker,
            "split":split,"task":task,"start_s":start,"end_s":end,"phones":ref,**audio,**(extra or {})}

def tsp(root,alignment):
    files={p.stem:p for p in Path(root).rglob("*.wav")}
    ph=collections.defaultdict(list);wd=collections.defaultdict(list);cache={};out=[]
    with gzip.open(alignment,"rt",encoding="utf-8") as f:
        for ln in f:
            ident,t,a,b,l=ln.strip().split("\t");(ph if t=="phone" else wd)[ident].append((float(a),float(b),l))
    for ident,segments in sorted(ph.items()):
        if ident not in files:continue
        speaker=files[ident].parent.name
        if speaker in {"CA","CB"}:continue
        starts=[a for a,b,l in wd[ident]]
        refs=[arpabet_phone(l) for _,_,l in segments]
        for i,(a,b,lab) in enumerate(segments[:-1]):
            actual=refs[i]; nxt=refs[i+1];c,d,_=segments[i+1]
            # Mirror earlier test's word-initial onset and minimum durations,
            # include /l/ as known out-of-set negative. Other phones retained
            # as context metadata only. No human test split allowed for TSP.
            if actual not in {"ɹ","w","l"} or round(a,2) not in {round(z,2) for z in starts} or b-a<.025 or d-c<.03:continue
            if nxt not in {"ɑ","æ","ʌ","ə","ɔ","aʊ","aɪ","ɛ","ɝ","ɚ","eɪ","ɪ","i","oʊ","ʊ","u","ɔɪ"}:continue
            audio=get_audio(files[ident],root,cache)
            out.append(row(cid="tsp-dev",speaker=speaker,recording=ident,split="development",audio=audio,task="contrast",
                start=a,end=min(d,b+.055),ident=f"tsp:{ident}:{i}",ref=[actual],extra={"phone_end_s":b,"following_phone":nxt,"raw_label":lab}))
    registry={"tsp-dev":{"version":"v2 2018; alignment from CHIMERA f277ac47d98cca339132dc56a615e78a8b7dd9c8",
                         "source":"https://www.mmsp.ece.mcgill.ca/Documents/Data/TSP-Speech-Database/",
                         "license":"Simplified BSD; Copyright (c) 2018 Peter Kabal","annotation":"forced_alignment",
                         "alignment_sha256":sha256(Path(alignment))}}
    return out,registry

def l2(root, split="test"):
    """Read only official manual annotation/ subtrees (not textgrid/).
    All 24 adults are reserved for test relative to the TSP development set.
    No corpus data is downloaded by this script.
    """
    root=Path(root).resolve();cache={};out=[];skipped=collections.Counter()
    if split!="test":raise ValueError("L2-ARCTIC reserved for test; do not train on frozen corpus")
    for path in sorted(root.glob("*/annotation/*.TextGrid")):
        speaker=path.parent.parent.name
        wav=path.parent.parent/"wav"/(path.stem+".wav")
        if not wav.is_file():raise ValueError(f"missing recording {wav}")
        tiers=textgrid(path);segments=tiers["phones"];audio=get_audio(wav,root,cache)
        labels=[]
        for a,b,raw in segments:
            try: labels.append((a,b,annotation_label(raw)))
            except ValueError:
                # Unknown corpus-specific tag must be manually audited,
                # not silently interpreted as expected or another phone.
                raise ValueError(f"{path}: invalid label {raw!r}")
        # Keep a canonical-instruction track for reporting substitutions only;
        # neither expected phones nor annotation details enter recognition.
        ref=[v["heard"] for _,_,v in labels if v["heard"]!=SIL]
        exp=[v["expected"] for _,_,v in labels if v["expected"]!=SIL]
        ident=f"l2:{speaker}:{path.stem}"
        out.append(row(cid="l2-arctic-manual",speaker=speaker,recording=ident,split=split,audio=audio,task="sequence",start=0,end=audio["duration_s"],
                       ident=ident+":sequence",ref=ref,extra={"expected_phones":exp,"annotation_sha256":sha256(path),
                       "unknown_reference_count":ref.count(UNKNOWN),"observed_edits":dict(collections.Counter(v["edit"] for _,_,v in labels))}))
        # Restricted diagnostic pairs: word-onset labels and following actual
        # vowel; a substitution to W is W, even if expected R.
        starts={round(a,2) for a,b,l in tiers.get("words",[]) if l.strip()}
        for i,(a,b,v) in enumerate(labels[:-1]):
            actual=v["heard"];c,d,nex=labels[i+1]
            if actual not in {"ɹ","w","l",UNKNOWN} or round(a,2) not in starts or b-a<.025 or d-c<.03:continue
            if nex["heard"] not in {"ɑ","æ","ʌ","ə","ɔ","aʊ","aɪ","ɛ","ɝ","ɚ","eɪ","ɪ","i","oʊ","ʊ","u","ɔɪ"}:continue
            out.append(row(cid="l2-arctic-manual",speaker=speaker,recording=ident,split=split,audio=audio,task="contrast",start=a,end=min(d,b+.055),
                       ident=ident+f":{i}",ref=[actual],extra={"expected_phones":[v["expected"]] if v["expected"]!=SIL else [],"phone_end_s":b,
                       "following_phone":nex["heard"],"raw_label":v["raw"],"deviation":v["deviation"],"negative_eligible":actual!=UNKNOWN,"annotation_sha256":sha256(path)}))
    if not out:raise ValueError("No matching manual annotation/ files: use authorized unpacked L2-ARCTIC v5.0 speaker directories")
    registry={"l2-arctic-manual":{"version":"v5.0 2020; manual annotation/ only (read speech)", "annotation":"manual_literal",
        "source":"https://psi.engr.tamu.edu/l2-arctic-corpus-docs/","license":"CC BY-NC 4.0; research only; Zhao et al. Interspeech 2018 DOI 10.21437/Interspeech.2018-1110"}}
    return out,registry

def synthetic(cli,root,revision):
    """Tiny synthetic smoke set; distinct male/female/child presets mapped
    to train/development/test; not held-out natural speaker evidence or M3.
    Nonword stimuli deliberately avoid dictionary/G2P normalization.
    """
    root=Path(root);root.mkdir(parents=True,exist_ok=True);cache={};out=[]
    for body,split in [("male","train"),("female","development"),("child","test")]:
        for raw,phone_list in [("ɹæbɪt",["ɹ","æ","b","ɪ","t"]),("wæbɪt",["w","æ","b","ɪ","t"]),("læbɪt",["l","æ","b","ɪ","t"]),("ɹi",["ɹ","i"]),("wi",["w","i"]),("li",["l","i"])]:
            # No stimulus text in input ID or filename; models consume PCM only.
            safe=hashlib.sha256(f"smoke-2026:{body}:{raw}".encode()).hexdigest()[:20]
            ident=f"synth:{safe}"; f=root/f"{safe}.wav"
            r=subprocess.run([str(cli),"render","speech",str(f),"ˈ"+raw,body],capture_output=True,text=True,check=True)
            if r.stderr.strip():raise ValueError(r.stderr)
            marks=re.findall(r"([^\s]+)@([\d.]+)",r.stdout)
            if len(marks)<2:raise ValueError(f"unexpected rendering marks: {r.stdout}")
            a,b=[float(t) for _,t in marks[:2]];audio=get_audio(f,root,cache)
            out.append(row(cid="chimera-smoke",speaker=body,recording=ident,split=split,audio=audio,task="sequence",start=0,end=audio["duration_s"],
                           ident=ident+":sequence",ref=phone_list,extra={"rendered_ipa":raw,"segment_marks":marks}))
            out.append(row(cid="chimera-smoke",speaker=body,recording=ident,split=split,audio=audio,task="contrast",start=a,end=min(audio["duration_s"],b+.05),
                           ident=ident+":onset",ref=phone_list[:1],extra={"phone_end_s":b}))
        # Deterministic out-of-inventory fixture; no real person recording.
        import wave,struct,random
        safe=hashlib.sha256(f"smoke-2026:{body}:noise".encode()).hexdigest()[:20]
        f=root/f"{safe}.wav";rng=random.Random({"male":17,"female":18,"child":19}[body])
        with wave.open(str(f),"wb") as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000)
            w.writeframes(struct.pack("<"+"h"*4800,*[rng.randrange(-1000,1001) for _ in range(4800)]))
        audio=get_audio(f,root,cache);ident=f"synth:{safe}"
        out.append(row(cid="chimera-smoke",speaker=body,recording=ident,split=split,audio=audio,task="contrast",start=0,end=audio["duration_s"],ident=ident,ref=[UNKNOWN]))
    return out,{"chimera-smoke":{"version":revision,"source":"https://github.com/jamesondh/chimera-vocal-synth","license":"Chimera code MIT; generated original isolated speech fixtures and random noise","annotation":"synthetic_known","cli_sha256":sha256(Path(cli))}}

def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__);subs=a.add_subparsers(dest="corpus",required=True)
    for name in ("tsp","l2-arctic","synthetic"):
        s=subs.add_parser(name);s.add_argument("--root",type=Path,required=True);s.add_argument("--manifest",type=Path,required=True);s.add_argument("--registry",type=Path,required=True)
        if name=="tsp":s.add_argument("--alignment",type=Path,required=True)
        if name=="synthetic":s.add_argument("--chimera",type=Path,required=True);s.add_argument("--revision",required=True)
    args=a.parse_args(argv)
    if args.corpus=="tsp":rows,sources=tsp(args.root,args.alignment)
    elif args.corpus=="l2-arctic":rows,sources=l2(args.root)
    else:rows,sources=synthetic(args.chimera,args.root,args.revision)
    rows=validate(rows,sources,args.root,True);write_jsonl(args.manifest,rows);write_json(args.registry,sources)
    print(json.dumps(summarize(rows,sources),ensure_ascii=False,indent=2))
if __name__=="__main__":main()

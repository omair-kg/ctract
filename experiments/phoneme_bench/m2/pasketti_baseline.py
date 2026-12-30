"""Frozen Pasketti greedy CTC comparator for development speech research.
Only public TSP adult development audio; no actual child recordings or test
corpus needed. Run local weights, no network inference, no language model.
"""
from __future__ import annotations
import argparse, collections, gzip, json, time, unicodedata
from pathlib import Path
import numpy as np
from acoustic_baseline import bench,crop,ci,PHONES
REVISION="675dfe392a2af7050f1374eeab4458cb1f003b3e"
REPO="drivendata/pasketti-phonetic"

def collapse(ids, vocab, blank=0):
    """Literal greedy CTC: collapse repeats BEFORE removing blanks."""
    out=[];previous=None
    for v in ids:
        v=int(v)
        if v!=previous and v!=blank:out.append(vocab.get(v,"<unk>"))
        previous=v
    return out

def onset(tokens):
    # First emitted phone, not first R/W/L anywhere in the output.
    # No correction of unrelated phones to the desired inventory.
    token=next((x for x in tokens if x!="|"),None)
    if token is None:return bench.UNKNOWN
    try:return bench.normalize_phone({"ʤ":"d͡ʒ","ʧ":"t͡ʃ"}.get(token,token))
    except ValueError:return bench.UNKNOWN

def char_tokens(tokens):
    # Character proxy following card's basic normalization policy; explicitly
    # not M1's phone-token PER (diphthongs may be two characters).
    out=[]
    for token in tokens:
        if token in (bench.UNKNOWN,"<blank>"):out.append(bench.UNKNOWN);continue
        token=token.replace("ɡ","g").replace("t͡ʃ","ʧ").replace("d͡ʒ","ʤ")
        token=unicodedata.normalize("NFD",token)
        out.extend(c for c in token if c not in "| ̃͜͡ˈˌ.")
    return out

def sequence_rows(rows,alignment):
    # Fixed first two qualifying filenames per adult speaker, not cherry
    # picked on model output. Use forced-aligner labels only as development.
    groups=collections.defaultdict(dict)
    for r in rows:groups[r["speaker_id"]][r["recording_id"]]=r
    phones=collections.defaultdict(list)
    with gzip.open(alignment,"rt",encoding="utf-8") as f:
        for line in f:
            ident,kind,a,b,label=line.strip().split("\t")
            if kind=="phone":phones[ident].append(bench.arpabet_phone(label))
    result=[]
    for g,recordings in sorted(groups.items()):
        for ident,r in sorted(recordings.items())[:2]:
            result.append({**r,"id":r["id"]+":full","start_s":0.0,"end_s":r["duration_s"],"task":"sequence",
                "phones":[p for p in phones[ident] if p!=bench.SIL]})
    return result

def run(args):
    import torch, transformers
    from transformers import Wav2Vec2Processor,WavLMForCTC
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    rows=bench.validate(bench.read_jsonl(args.manifest),json.loads(args.registry.read_text()),args.audio_root,True)
    if any(r["split"]!="development" or r["corpus"]!="tsp-dev" or r["task"]!="contrast" for r in rows):
        raise ValueError("this evaluation is restricted to public TSP development")
    # Only local safe tensors; no remote code or untrusted pickle.
    processor=Wav2Vec2Processor.from_pretrained(args.model,local_files_only=True)
    model=WavLMForCTC.from_pretrained(args.model,local_files_only=True,use_safetensors=True).eval()
    vocab={int(v):k for k,v in json.loads((args.model/"vocab.json").read_text()).items()}
    assert model.config.pad_token_id==0
    def decode(items):
        started=time.perf_counter();out=[]
        for i in range(0,len(items),args.batch):
            batch=items[i:i+args.batch]
            wavs=[crop(args.audio_root,{k:x[k] for k in ("audio_path","start_s","end_s")}) for x in batch]
            if any(len(w)<400 for w in wavs):raise ValueError("audio too short for WavLM")
            enc=processor(wavs,sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors="pt")
            with torch.inference_mode():
                logits=model(**enc).logits
                ids=logits.argmax(-1)
                n=model._get_feat_extract_output_lengths(enc["attention_mask"].sum(-1))
                for seq,num in zip(ids,n):out.append(collapse(seq[:int(num)].tolist(),vocab))
            if i% (args.batch*10)==0:print(f"{i+len(batch)}/{len(items)}",flush=True)
        return out,time.perf_counter()-started
    preds,t=decode(rows)
    out=[{"id":r["id"],"phones":[onset(p)],"confidence":None} for r,p in zip(rows,preds)]
    full=sequence_rows(rows,args.alignment)
    seq,ts=decode(full)
    ec=collections.Counter()
    for r,p in zip(full,seq):ec.update(bench.edit_counts(char_tokens(r["phones"]),char_tokens(p)))
    err=sum(ec[k] for k in ("substitutions","insertions","deletions"))/ec["reference_phones"]
    report={"scope":"Frozen child-trained model, adult TSP development only; forced-aligned reference, no confirmatory result.",
        "model":REPO,"revision":REVISION,"weights_sha256":bench.sha256(args.model/"model.safetensors"),
        "code_sha256":bench.sha256(Path(__file__)),"manifest_sha256":bench.sha256(args.manifest),
        "registry_sha256":bench.sha256(args.registry),"alignment_sha256":bench.sha256(args.alignment),
        "torch":torch.__version__,"transformers":transformers.__version__,"threads":args.threads,"batch":args.batch,
        "decoding":"raw greedy CTC, first emitted token for crop, no LM/lexicon",
        "contrast":bench.metric(rows,out)["contrast"],"contrast_ci":ci(rows,out),
        "contrast_runtime_s":t,"full_utterance_character_proxy":{"utterances":len(full),"speakers":len({r["speaker_id"] for r in full}),
         "seconds":sum(r["duration_s"] for r in full),"decoding_runtime_s":ts,"edit_counts":dict(ec),"character_error_rate":err},
        "confirmatory_gate_passed":False}
    args.out.mkdir(parents=True,exist_ok=True)
    bench.write_json(args.out/"pasketti-report.json",report)
    bench.write_jsonl(args.out/"pasketti-local-predictions.jsonl",out)
    print(json.dumps(report,indent=2,ensure_ascii=False))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","registry","audio-root","alignment","model","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--batch",type=int,default=16)
    run(p.parse_args())
if __name__=="__main__":main()

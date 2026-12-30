"""Speaker-disjoint oracle-crop acoustic baseline. No lexicon or word model.
Local model files are trusted-only joblib artifacts; never load untrusted models.
"""
from __future__ import annotations
import argparse, json, math, platform, sys, time
from pathlib import Path
import numpy as np
from scipy import __version__ as scipy_version
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import resample_poly
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import joblib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import benchmark as bench

RATE=16000
PHONES=("ɹ","w","l")
SEED=2026
VERSION="m2-acoustic-crop-v1"
MEL=2595*np.log10(1+np.linspace(0,RATE/2,257)/700)
EDGES=np.linspace(2595*np.log10(1+60/700),2595*np.log10(1+7600/700),42)
FB=np.maximum(0,np.minimum(
    (MEL[None,:]-EDGES[:-2,None])/(EDGES[1:-1,None]-EDGES[:-2,None]),
    (EDGES[2:,None]-MEL[None,:])/(EDGES[2:,None]-EDGES[1:-1,None])))
CANDIDATES=(("logistic",.1),("logistic",1.),("logistic",10.),
            ("rbf",1.),("rbf",10.),("rbf",100.))

def crop(root, item):
    # Only allowed keys are paths, opaque IDs and the oracle crop bounds.
    # No internal phone boundary, reference, vowel, spelling or speaker data.
    fs,x=wavfile.read(bench.path_in(root,item["audio_path"]))
    a,b=item["start_s"],item["end_s"]
    if not (0<=a<b<=len(x)/fs+1e-6):raise ValueError("invalid crop")
    x=x[round(a*fs):round(b*fs)]
    if not len(x):raise ValueError("empty crop")
    if np.issubdtype(x.dtype,np.unsignedinteger):
        mid=(np.iinfo(x.dtype).max+1)/2
        x=(x.astype(float)-mid)/mid
    elif np.issubdtype(x.dtype,np.signedinteger):
        x=x.astype(float)/abs(np.iinfo(x.dtype).min)
    else:x=x.astype(float)
    if x.ndim==2:x=x.mean(axis=1)
    if not np.all(np.isfinite(x)):raise ValueError("nonfinite audio")
    g=math.gcd(RATE,fs)
    return resample_poly(x,RATE//g,fs//g)

def features(x):
    """Fixed 12 temporal samples of 25 ms MFCCs (excluding gain), and deltas.
    Reflect at crop boundaries, never read samples outside the allowed crop.
    """
    if len(x)<2:return None
    x=x-np.mean(x)
    rms=np.sqrt(np.mean(x*x))
    if rms<1e-4:return None
    x=x/rms
    x=np.r_[x[:1],x[1:]-.97*x[:-1]]
    padded=np.pad(x,(200,200),mode="reflect")
    centers=np.round(np.linspace(0,len(x)-1,12)).astype(int)
    frames=padded[centers[:,None]+np.arange(400)]*np.hanning(400)
    power=np.abs(np.fft.rfft(frames,512))**2
    e=power@FB.T
    log=np.log(np.maximum(e,np.maximum(e.max(axis=1,keepdims=True)*1e-7,1e-14)))
    cep=dct(log,type=2,norm="ortho",axis=1)[:,1:14]
    # Time-normalized trajectory, not reference timing; duration is observed.
    return np.r_[cep.ravel(),np.diff(cep,axis=0).ravel(),np.log(len(x)/RATE)]

def extract(root, inputs):
    return [features(crop(root,item)) for item in inputs]

def estimator(candidate):
    kind,c=candidate
    model=(LogisticRegression(C=c,class_weight="balanced",max_iter=2000,random_state=SEED)
           if kind=="logistic" else SVC(C=c,kernel="rbf",gamma="scale",class_weight="balanced"))
    return make_pipeline(StandardScaler(),model)

def predict(model, feats, inputs):
    valid=[i for i,f in enumerate(feats) if f is not None]
    phones=[bench.UNKNOWN]*len(feats)
    if valid:
        for i,p in zip(valid,model.predict(np.stack([feats[i] for i in valid]))):phones[i]=str(p)
    # No calibrated confidence claim: SVC scores and class-weighted
    # logistic probabilities are not calibrated on unseen speakers.
    return [{"id":x["id"],"phones":[p],"confidence":None} for x,p in zip(inputs,phones)]

def folds(y,groups,n,seed):
    pairs=list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,groups))
    seen=[]
    for tr,va in pairs:
        assert not set(groups[tr])&set(groups[va])
        if set(y[tr])!=set(PHONES) or set(y[va])!=set(PHONES):raise ValueError("fold lacks class")
        seen.extend(va.tolist())
    assert sorted(seen)==list(range(len(y)))
    return pairs

def macro3(y,p): return float(np.mean([np.mean(p[y==c]==c) for c in PHONES]))
def select(X,y,g,n,seed):
    pairs=folds(y,g,n,seed)
    scores=[]
    for c in CANDIDATES:
        p=np.empty(len(y),dtype=y.dtype)
        for tr,va in pairs:p[va]=estimator(c).fit(X[tr],y[tr]).predict(X[va])
        scores.append(macro3(y,p))
    return CANDIDATES[int(np.argmax(scores))],scores

def ci(rows,pred,iterations=2000):
    # Resample speakers, not segments. Use aggregate confusion counts for speed.
    groups=sorted({r["speaker_id"] for r in rows})
    counts=np.zeros((len(groups),2,2),dtype=int) # primary hits, totals
    for r,p in zip(rows,pred):
        label=r["phones"][0]
        if label in PHONES[:2]:
            a=groups.index(r["speaker_id"]);b=PHONES.index(label)
            counts[a,b,0]+=p["phones"][0]==label;counts[a,b,1]+=1
    rng=np.random.default_rng(SEED);values=[]
    for _ in range(iterations):
        c=counts[rng.integers(len(groups),size=len(groups))].sum(axis=0)
        if np.all(c[:,1]):values.append(float(np.mean(c[:,0]/c[:,1])))
    return {"ci95":np.quantile(values,[.025,.975]).tolist(),"draws":len(values),"seed":SEED,"unit":"speaker"}

def train(args):
    started=time.perf_counter()
    rows=bench.validate(bench.read_jsonl(args.manifest),json.loads(args.registry.read_text()),args.audio_root,True)
    if any(r["split"]!="development" or r["corpus"]!="tsp-dev" or r["task"]!="contrast" or r["phones"][0] not in PHONES for r in rows):
        raise ValueError("training requires exclusively TSP development contrast rows")
    inputs=list(bench.inference_inputs(rows));fs=extract(args.audio_root,inputs)
    if any(f is None for f in fs):raise ValueError("silent training crop: inspect data")
    X=np.stack(fs);y=np.array([r["phones"][0] for r in rows]);g=np.array([r["speaker_id"] for r in rows])
    # Enforce group identity even for identical recording hashes.
    hash_groups={}
    for r in rows:
        old=hash_groups.setdefault(r["sha256"],r["speaker_id"])
        if old!=r["speaker_id"]:raise ValueError("duplicate recording across speakers")
    p=np.empty(len(y),dtype=y.dtype);outer=[]
    for k,(tr,va) in enumerate(folds(y,g,5,SEED)):
        chosen,scores=select(X[tr],y[tr],g[tr],3,SEED+k+1)
        p[va]=estimator(chosen).fit(X[tr],y[tr]).predict(X[va])
        outer.append({"train_speakers":len(set(g[tr])),"validation_speakers":len(set(g[va])),
                      "n_validation":len(va),"selected":list(chosen),"inner_macro3":scores,
                      "validation_macro3":macro3(y[va],p[va])})
    preds=[{"id":r["id"],"phones":[str(v)],"confidence":None} for r,v in zip(rows,p)]
    chosen,scores=select(X,y,g,5,SEED)
    model=estimator(chosen).fit(X,y)
    args.out.mkdir(parents=True,exist_ok=True)
    artifact=args.out/"model.joblib"
    joblib.dump({"version":VERSION,"estimator":model,"candidate":chosen},artifact)
    bench.write_jsonl(args.out/"development-predictions.jsonl",preds)
    report={"scope":"Development only; oracle-bounded onset plus following transition, forced-aligned TSP labels. Not independent human confirmation or a full phone decoder.",
        "code_version":VERSION,"code_sha256":bench.sha256(Path(__file__)),"manifest_sha256":bench.sha256(args.manifest),
        "registry_sha256":bench.sha256(args.registry),"model_sha256":bench.sha256(artifact),
        "predictions_sha256":bench.sha256(args.out/"development-predictions.jsonl"),
        "runtime_s":time.perf_counter()-started,"python":platform.python_version(),"numpy":np.__version__,
        "scipy":scipy_version,"sklearn":sklearn.__version__,"platform":platform.machine(),
        "n":len(rows),"speakers":len(set(g)),"seed":SEED,"feature_dim":X.shape[1],"candidates":[list(c) for c in CANDIDATES],
        "outer_folds":outer,"metrics":bench.metric(rows,preds),"macro3":macro3(y,p),"primary_balanced_accuracy_ci":ci(rows,preds),
        "final_candidate":list(chosen),"full_development_selection_macro3":scores,
        "confirmatory_gate_passed":False,"sequence_per":None}
    bench.write_json(args.out/"report.json",report)
    print(json.dumps(report,indent=2,ensure_ascii=False))

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    a=sub.add_parser("train")
    for flag in ("manifest","registry","audio-root","out"):a.add_argument("--"+flag,type=Path,required=True)
    a=sub.add_parser("predict")
    for flag in ("inputs","audio-root","model","out"):a.add_argument("--"+flag,type=Path,required=True)
    args=parser.parse_args()
    if args.command=="train":train(args)
    else:
        artifact=joblib.load(args.model)
        if artifact["version"]!=VERSION:raise ValueError("incompatible model")
        items=list(bench.read_jsonl(args.inputs))
        if any(set(x)!={"id","audio_path","start_s","end_s"} for x in items):raise ValueError("expected label-free contrast input")
        bench.write_jsonl(args.out,predict(artifact["estimator"],extract(args.audio_root,items),items))
if __name__=="__main__":main()

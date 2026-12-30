"""Independent controlled stationary Rust waveform inversion.

Known ideal-flow source, fixed template anatomy, three free geometric controls,
one positive nuisance gain. No natural-speech or geometry uniqueness claim.
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, itertools, json, math, platform, subprocess, time
from pathlib import Path
import numpy as np
import torch
from ctract_chimera import ExactGeometry, NEUTRAL
from ctract_chimera.acoustics import HumanAcoustics
from ctract_chimera.topology import build_human
from ctract_chimera.anatomy import Anatomy,ARTIC_MIN,ARTIC_MAX

ROOT=Path(__file__).resolve().parents[2]
ORACLE_REV="eed4a5ff2695ad151df2210d012b2a4ab584f099"
NATIVE=96000
FREQ=np.arange(1,25)*250.
WINDOW=12288
COUNT=100
SEED=312026
DEV_SEED=312025
IDX=[0,7,12]
NAMES=["jaw","lip_aperture","larynx","flow_gain"]
# Declared local open-tract experimental domain, narrower than ARTIC_SPECS.
# Known template body and all other controls fixed, not inferred from sound.
LOW=np.array([.30,.35,-.65]);HIGH=np.array([1.20,1.30,.65])
RANGE=np.array([ARTIC_MAX[i]-ARTIC_MIN[i] for i in IDX])
GAIN_MIN,GAIN_MAX=.25,4.
PHASE=.2
STEPS=35
BATCH=8
GRID=5

def hashfile(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def source():
    # 32 complete periods to settle; score final 32 periods (128 ms).
    t=np.arange(2*WINDOW)/NATIVE
    base=.0001*np.sin(2*np.pi*t[:,None]*FREQ+np.arange(24)*.41).sum(-1)/np.sqrt(24)
    fade=np.sin(np.linspace(0,np.pi/2,1536))**2
    base[:len(fade)]*=fade
    return base

def spectral(wave):
    # Literal complex DFT at stimuli's 24 frequencies; no truth poses or
    # spectral transfer supplied by the Rust oracle enter inversion.
    f=np.fft.rfft(np.asarray(wave)[-WINDOW:])
    bins=np.rint(FREQ*WINDOW/NATIVE).astype(int)
    return f[bins]

def sha_array(x):
    return hashlib.sha256(np.asarray(x,dtype="<f8").tobytes()).hexdigest()

def truth_table(seed,n):
    r=np.random.default_rng(seed)
    q=r.uniform(LOW+.03*(HIGH-LOW),HIGH-.03*(HIGH-LOW),size=(n,3))
    gain=r.uniform(.65,1.55,n)
    return np.c_[q,gain]

def generate_one(oracle,index,truth,base):
    pose=np.array(NEUTRAL,float);pose[IDX]=truth[:3]
    request={"anatomy":[1.,1.,2.25,4.6],"artic":pose.tolist(),"source":(base*truth[3]).tolist(),
             "fs":float(NATIVE),"freqs":[]}
    r=subprocess.run([str(oracle)],input=json.dumps(request),text=True,capture_output=True,check=True)
    data=json.loads(r.stdout)
    audio=np.asarray(data["audio"],float)
    if len(audio)!=len(base) or not np.isfinite(audio).all():raise ValueError(f"invalid oracle target {index}")
    if not np.allclose(data["artic"],pose,atol=1e-12,rtol=0):raise ValueError("Rust clamped pose")
    # Verify stationarity of spectral observations: compare preceding and last
    # half-window (each integer number of tone periods).
    half=WINDOW//2;bins=np.rint(FREQ*half/NATIVE).astype(int)
    a=np.fft.rfft(audio[-WINDOW:-half])[bins];b=np.fft.rfft(audio[-half:])[bins]
    settle=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
    return index,spectral(audio),{"id":index,"truth":truth.tolist(),"audio_sha256":sha_array(audio),
            "settling_relative_difference":settle,"audio_rms":float(np.sqrt(np.mean(audio[-WINDOW:]**2)))}

def generate(oracle,seed,n,out,workers):
    base=source();truths=truth_table(seed,n)
    began=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        rows=list(ex.map(lambda item:generate_one(oracle,item[0],item[1],base),enumerate(truths)))
    targets=np.stack([r[1] for r in rows]);meta=[r[2] for r in rows]
    if len({r["audio_sha256"] for r in meta})!=n:raise ValueError("duplicate target audio")
    if np.any(np.linalg.norm(targets,axis=1)<1e-12):raise ValueError("silent target")
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/"observed.npy",targets,allow_pickle=False)
    (out/"truth.json").write_text(json.dumps({"seed":seed,"oracle_revision":ORACLE_REV,
        "oracle_sha256":hashfile(oracle),"source_sha256":sha_array(base),"frequency_hz":FREQ.tolist(),
        "generation_s":time.perf_counter()-began,"rows":meta},indent=2,allow_nan=False)+"\n")
    print(f"Generated {n} independent targets; max settling difference {max(r['settling_relative_difference'] for r in meta):.3g}",flush=True)

class Forward:
    def __init__(self):
        self.geom=ExactGeometry()
        self.a=HumanAcoustics(build_human(NATIVE,Anatomy()))
        self.freq=torch.tensor(FREQ,dtype=torch.float64)
        self.base=torch.tensor(NEUTRAL,dtype=torch.float64)[None,:]
        self.basis=torch.nn.functional.one_hot(torch.tensor(IDX),17).to(torch.float64)
        self.source=torch.tensor(spectral(source()),dtype=torch.complex128)
        self.derivative=-NATIVE*torch.expm1(-2j*torch.pi*self.freq/NATIVE)
        self.low=torch.tensor(LOW,dtype=torch.float64);self.span=torch.tensor(HIGH-LOW,dtype=torch.float64)
    def spectrum(self,q):
        pose=self.base*(1-self.basis.sum(0))+q@self.basis
        g=self.geom(pose,mode="fit",temperature=.05)
        el=self.a.elements(g["ph"],g["orl"],g["ph_len"],g["or_len"],g["velum"],temperature=1e-5)
        nodes,_=self.a.discrete_responses(el,self.freq,temperature=1e-5)
        return nodes[...,self.a.inject]*self.derivative*self.source

def eliminate_gain(s,t):
    # Closed-form positive gain under joint magnitude and phase residual,
    # clipped to predefined bounds. Gain is inferred, never read from truth.
    numerator=(s.abs()*t.abs()).sum(-1)+PHASE*(s.conj()*t).real.sum(-1)
    denominator=(1+PHASE)*s.abs().square().sum(-1)
    return (numerator/denominator.clamp_min(1e-30)).clamp(GAIN_MIN,GAIN_MAX)

def measure(s,t):
    gain=eliminate_gain(s,t)
    sg=s*gain[...,None]
    denom=t.abs().square().sum(-1).clamp_min(1e-30)
    mag=(sg.abs()-t.abs()).square().sum(-1)/denom
    phase=(sg-t).abs().square().sum(-1)/denom
    return mag+PHASE*phase,gain,mag,phase

def grid_codebook(fw):
    # Grid prior is fixed a priori and independent of oracle targets.
    q=torch.tensor(list(itertools.product(*[np.linspace(a+.02*(b-a),b-.02*(b-a),GRID) for a,b in zip(LOW,HIGH)])),dtype=torch.float64)
    with torch.no_grad():s=torch.cat([fw.spectrum(q[i:i+BATCH]) for i in range(0,len(q),BATCH)])
    return q,s

def fit_batch(fw,t,starts):
    init=starts.clone()
    z=torch.logit((init-fw.low)/fw.span).detach().requires_grad_(True)
    optim=torch.optim.LBFGS([z],lr=.8,max_iter=STEPS,line_search_fn="strong_wolfe",
                             tolerance_grad=1e-11,tolerance_change=1e-13)
    calls=0
    def closure():
        nonlocal calls
        optim.zero_grad()
        q=fw.low+fw.span*z.sigmoid()
        cost=measure(fw.spectrum(q),t)[0].mean()
        if not torch.isfinite(cost):raise ValueError("nonfinite cost")
        cost.backward();calls+=1;return cost
    optim.step(closure)
    with torch.no_grad():
        q=fw.low+fw.span*z.sigmoid()
        loss,gain,mag,phase=measure(fw.spectrum(q),t)
    return q,gain,loss,mag,phase,calls

def run_fit(indir,out,threads):
    torch.set_num_threads(threads)
    torch.manual_seed(2026)
    began=time.perf_counter()
    fw=Forward()
    targets=torch.tensor(np.load(indir/"observed.npy",allow_pickle=False),dtype=torch.complex128)
    # Fit takes observed spectrum and fixed physical prior only; truth loaded
    # below after predictions written. No per-case target labels seen by model.
    grid,s=grid_codebook(fw)
    with torch.no_grad():
        costs=measure(s[None,:,:],targets[:,None,:])[0]
        nn=costs.argsort(dim=1)[:,:2]
    predictions=[]
    for i in range(0,len(targets),BATCH):
        t=targets[i:i+BATCH]
        # Fixed neutral and two acoustically nearest grid starts, same budget.
        initial=[torch.tensor([NEUTRAL[j] for j in IDX],dtype=torch.float64).expand(len(t),-1),
                 grid[nn[i:i+len(t),0]],grid[nn[i:i+len(t),1]]]
        runs=[]
        with torch.no_grad():neutral_loss=measure(fw.spectrum(initial[0]),t)[0]
        for q in initial:runs.append(fit_batch(fw,t,q))
        for k in range(len(t)):
            options=[]
            for j,(q,g,l,m,p,calls) in enumerate(runs):
                options.append({"start":j,"controls":q[k].tolist()+[float(g[k])],
                                "objective":float(l[k]),"magnitude_loss":float(m[k]),
                                "complex_loss":float(p[k]),"closure_calls_batch":calls})
            best=min(options,key=lambda o:o["objective"])
            predictions.append({"id":i+k,"initial_neutral_objective":float(neutral_loss[k]),
                              "selected":best,"all_starts":options})
        print(f"Fitted {len(predictions)}/{len(targets)}",flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/"predictions.json").write_text(json.dumps(predictions,indent=2,allow_nan=False)+"\n")
    elapsed=time.perf_counter()-began
    # Scorer only: join truth after prediction file is frozen.
    data=json.loads((indir/"truth.json").read_text())
    rows=data["rows"]
    if len(rows)!=len(predictions):raise ValueError("mismatched target count")
    evaluated=[]
    for r,p in zip(rows,predictions):
        if r["id"]!=p["id"]:raise ValueError("target/prediction ordering")
        v=np.asarray(p["selected"]["controls"]);truth=np.asarray(r["truth"])
        e=np.abs(v[:3]-truth[:3])/RANGE
        reduction=1-p["selected"]["objective"]/max(p["initial_neutral_objective"],1e-30)
        bounded=bool(np.all(np.isfinite(v)) and np.all(v[:3]>=LOW) and np.all(v[:3]<=HIGH) and GAIN_MIN<=v[3]<=GAIN_MAX)
        settled=r["settling_relative_difference"]<=.01
        evaluated.append({"id":r["id"],"truth":truth.tolist(),"predicted":v.tolist(),"geometry_range_normalized_abs_error":e.tolist(),
                         "mean_geometry_error":float(e.mean()),"gain_absolute_error":float(abs(v[3]-truth[3])),
                         "loss_reduction":float(reduction),"finite_within_bounds":bounded,"settled":settled,
                         "settling_relative_difference":r["settling_relative_difference"],"objective":p["selected"]["objective"],
                         "start":p["selected"]["start"],"audio_sha256":r["audio_sha256"]})
    def med(k):return float(np.median([r[k] for r in evaluated]))
    bounded=float(np.mean([r["finite_within_bounds"] for r in evaluated]))
    settled=float(np.mean([r["settled"] for r in evaluated]))
    n=len(evaluated)
    restricted_pass=bool(n>=COUNT and data["seed"]==SEED and med("mean_geometry_error")<=.10 and bounded>=.90 and settled==1 and med("loss_reduction")>=.80)
    report={"scope":"Independent bounded stationary multisine Rust audio; fixed remaining anatomy/source, known aligned clock. Not moving speech, complete M3, or physiological validity.",
            "seed":data["seed"],"targets":n,"oracle_revision":data["oracle_revision"],"oracle_sha256":data["oracle_sha256"],
            "source_sha256":data["source_sha256"],"observed_sha256":hashfile(indir/"observed.npy"),
            "truth_sha256":hashfile(indir/"truth.json"),"predictions_sha256":hashfile(out/"predictions.json"),
            "code_sha256":hashfile(Path(__file__)),"torch":torch.__version__,"numpy":np.__version__,"hardware":platform.machine(),
            "thread_count":threads,"grid_steps_per_dimension":GRID,"optimization_steps":STEPS,"multi_starts":3,
            "bounds":dict(zip(NAMES,list(zip(LOW.tolist()+[GAIN_MIN],HIGH.tolist()+[GAIN_MAX])))),
            "normalized_geometry_error_denominator":dict(zip(NAMES[:3],RANGE.tolist())),
            "gain_model":"analytic bounded positive gain","phase_weight":PHASE,"generation_s":data["generation_s"],"fit_s":elapsed,
            "median_mean_geometry_error":med("mean_geometry_error"),"median_loss_reduction":med("loss_reduction"),
            "fraction_finite_within_bounds":bounded,"fraction_settled":settled,"median_gain_absolute_error":med("gain_absolute_error"),
            "median_objective":med("objective"),"p90_mean_geometry_error":float(np.quantile([r["mean_geometry_error"] for r in evaluated],.9)),
            "restricted_stationary_gate_passed":restricted_pass,"M3_full_gate_passed":False,"cases":evaluated}
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="cases"},indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("generate");a.add_argument("--out",type=Path,required=True)
    a.add_argument("--oracle",type=Path,required=True);a.add_argument("--development",action="store_true");a.add_argument("--workers",type=int,default=4)
    a=sub.add_parser("fit");a.add_argument("--inputs",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    if args.action=="generate":generate(args.oracle,DEV_SEED if args.development else SEED,5 if args.development else COUNT,args.out,args.workers)
    else:run_fit(args.inputs,args.out,args.threads)
if __name__=="__main__":main()

"""Small, fixed-source M3 pilot using the shipped, previously seen Rust fixture.

Not the preregistered 100-case held-out M3 test. Characterize optimizer and
sensitivity to observation mismatch before generating independent targets.
"""
from __future__ import annotations
import argparse, hashlib, json, math, platform, time
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import torch
from ctract_chimera import ExactGeometry, Renderer
from ctract_chimera.anatomy import ARTIC_MIN, ARTIC_MAX

ROOT=Path(__file__).resolve().parents[2]
FIXTURE=ROOT/"tests/fixtures/fit.json"
KEYS=("jaw","lip_aperture","larynx","flow_gain")
INDICES=(0,7,12)
# Gain is dimensionless nuisance, fixed pilot bounds (not an anatomy range).
BOUNDS=np.array([(ARTIC_MIN[i],ARTIC_MAX[i]) for i in INDICES]+[(.25,4.0)])
# Fixed perturbed starts; neutral matches the shipped fixture, so not an honest
# recovery test. Include no truth-dependent initializer in these experiments.
STARTS=((.85,1.05,.2,1.1),(1.2,.35,-.3,.8),(.2,1.25,.5,1.4))
SCENARIOS=(
    ("clean",0,.2),("clean",1,.2),("clean",2,.2),
    ("gain_1.4",0,.2),("gain_1.4",1,.2),
    ("shift_8_samples",0,.2),("shift_8_samples",0,0.),
    ("8k_roundtrip",0,.2),("8k_roundtrip",1,.2),
)

def target_for(row,condition):
    y=np.array(row["audio"],dtype=float)
    expected=np.array([row["expected"][k] for k in KEYS])
    if condition=="gain_1.4":y*=1.4;expected[-1]*=1.4
    elif condition=="shift_8_samples":y=np.r_[np.zeros(8),y[:-8]]
    elif condition=="8k_roundtrip":y=resample_poly(resample_poly(y,1,2),2,1)[:len(y)]
    elif condition!="clean":raise ValueError(condition)
    return y,expected

def fit(row,condition,start_index,phase_weight,steps):
    began=time.perf_counter()
    y,expected=target_for(row,condition)
    dtype=torch.float64
    source=torch.tensor([row["source"]],dtype=dtype)
    target=torch.tensor(y[None,:],dtype=dtype)
    base=torch.tensor([row["artic"]],dtype=dtype)
    basis=torch.nn.functional.one_hot(torch.tensor(INDICES),17).to(dtype)
    low=torch.tensor(BOUNDS[:,0],dtype=dtype)
    span=torch.tensor(BOUNDS[:,1]-BOUNDS[:,0],dtype=dtype)
    init=torch.tensor(STARTS[start_index],dtype=dtype)
    z=torch.logit((init-low)/span).detach().requires_grad_(True)
    geom=ExactGeometry();render=Renderer(block_size=2048,ir_length=4096,response_fft=16384)
    window=torch.hann_window(source.shape[-1],dtype=dtype)
    target_s=torch.fft.rfft(target*window)
    denom=target_s.abs().square().sum()
    optim=torch.optim.LBFGS([z],lr=.8,max_iter=steps,line_search_fn="strong_wolfe",
                             tolerance_grad=1e-10,tolerance_change=1e-12)
    history=[]
    def spectrum(p):
        pose=base*(1-basis.sum(0))+p[:3]@basis
        g={k:v[:,None] for k,v in geom(pose,mode="fit",temperature=.05).items()}
        x=render(source*p[3],g,1,temperature=1e-5)
        return torch.fft.rfft(x*window)
    def closure():
        optim.zero_grad()
        p=low+span*z.sigmoid()
        s=spectrum(p)
        loss=((s.abs()-target_s.abs()).square().sum()+phase_weight*(s-target_s).abs().square().sum())/denom
        loss.backward()
        history.append(float(loss.detach()))
        return loss
    optim.step(closure)
    final=float(closure().detach())
    values=(low+span*z.sigmoid()).detach().numpy()
    errors=np.abs(values-expected)/(BOUNDS[:,1]-BOUNDS[:,0])
    # Compute the same magnitude and phase residuals independently of objective.
    with torch.no_grad():
        s=spectrum(torch.tensor(values,dtype=dtype))
        mag=float((s.abs()-target_s.abs()).square().sum()/denom)
        complex_err=float((s-target_s).abs().square().sum()/denom)
    return {"condition":condition,"start":start_index,"initial_controls":dict(zip(KEYS,STARTS[start_index])),
            "phase_weight":phase_weight,"initial_loss":history[0],"final_loss":final,
            "magnitude_loss":mag,"complex_loss":complex_err,
            "loss_reduction_fraction":1-final/history[0] if history[0] else None,
            "estimated_controls":dict(zip(KEYS,values.tolist())),"expected_controls":dict(zip(KEYS,expected.tolist())),
            "normalized_absolute_error":dict(zip(KEYS,errors.tolist())),
            "mean_anatomical_control_error":float(errors[:3].mean()),"max_anatomical_control_error":float(errors[:3].max()),
            "finite_within_bounds":bool(np.isfinite(values).all() and np.all(values>=BOUNDS[:,0]) and np.all(values<=BOUNDS[:,1])),
            "closure_calls":len(history),"runtime_s":time.perf_counter()-began}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=30)
    parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(2026)
    row=json.loads(FIXTURE.read_text())
    assert row["output_fs"]==16000
    results=[]
    for c,i,p in SCENARIOS:
        r=fit(row,c,i,p,args.steps)
        print(json.dumps(r),flush=True);results.append(r)
    payload={"scope":"Development pilot on previously seen shipped Rust fixture; no independent targets or human claims",
        "fixture_sha256":hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),"fixture_revision":row["revision"],
        "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch":torch.__version__,"numpy":np.__version__,"cpu":platform.machine(),
        "threads":args.threads,"steps":args.steps,"bounds":dict(zip(KEYS,BOUNDS.tolist())),
        "cases":results,"M3_gate_passed":False}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()

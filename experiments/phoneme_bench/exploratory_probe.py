"""Small Chimera analysis-by-synthesis probe, not an unrestricted phone decoder.
Test 1: forced-choice rabbit/wabbit from three synthetic bodies (leave-body-out).
Test 2: classify word-initial /ɹ/ vs /w/ from oracle-aligned human TSP segments.
Uses only Chimera templates and waveform-derived mel cepstra; no text LM.
"""
import argparse, collections, gzip, json, math, re, subprocess
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.fft import dct

SR=16000
PHONES={'R':'ɹ','W':'w'}
VOWELS={'AA':'ɑ','AE':'æ','AH':'ʌ','AO':'ɔ','AW':'aʊ','AY':'aɪ','EH':'ɛ','ER':'ɝ','EY':'eɪ','IH':'ɪ','IY':'i','OW':'oʊ','UH':'ʊ','UW':'u'}
BODIES=['male','female','child']
MEL=2595*np.log10(1+np.linspace(0,8000,257)/700)
EDGES=np.linspace(2595*np.log10(1+60/700),2595*np.log10(1+7600/700),42)
FB=np.maximum(0,np.minimum((MEL[None,:]-EDGES[:-2,None])/(EDGES[1:-1,None]-EDGES[:-2,None]),(EDGES[2:,None]-MEL[None,:])/(EDGES[2:,None]-EDGES[1:-1,None])))

def read_wave(path):
    fs,x=wavfile.read(path)
    if np.issubdtype(x.dtype,np.integer): x=x.astype(float)/max(abs(np.iinfo(x.dtype).min),np.iinfo(x.dtype).max)
    else:x=x.astype(float)
    if x.ndim==2:x=x.mean(axis=1)
    g=math.gcd(fs,SR)
    return resample_poly(x,SR//g,fs//g)

def cepstra(x,times):
    # Each window is locally normalised by discarding c0.
    x=np.r_[x[:1],x[1:]-.97*x[:-1]]
    x=np.pad(x,200)
    centers=np.clip(np.round(np.array(times)*SR).astype(int),0,len(x)-400)
    frames=x[centers[:,None]+np.arange(400)]*np.hanning(400)
    power=np.abs(np.fft.rfft(frames,512))**2
    energies=power@FB.T
    log=np.log(np.maximum(energies,np.maximum(energies.max(axis=1,keepdims=True)*1e-7,1e-14)))
    return dct(log,type=2,norm="ortho",axis=1)[:,1:13]

def feature(x,start,transition,end):
    # Oracle timing is used exclusively for this first-stage classification experiment.
    assert start<transition
    t=np.r_[np.linspace(start+.18*(transition-start),transition-.08*(transition-start),6), np.linspace(transition+.005,min(end-.005,transition+.055),4)]
    return cepstra(x,t)

def distance(a,b):
    # Fixed time-normalised onset/transition, with more weight on consonant.
    return float(np.mean((a[:6]-b[:6])**2)*.75 + np.mean((a[6:]-b[6:])**2)*.25)

def evaluate(items,templates,oracle_vowel=False,heldout_body=False):
    confusion={p:{q:0 for q in PHONES} for p in PHONES}
    for true,v,body,feat in items:
        scores={p:min(distance(feat,x) for q,vv,bb,x in templates if q==p and (not oracle_vowel or vv==v) and (not heldout_body or bb!=body)) for p in PHONES}
        pred=min(scores,key=scores.get); confusion[true][pred]+=1
    recalls={p:confusion[p][p]/max(1,sum(confusion[p].values())) for p in PHONES}
    return {'confusion':confusion,'recall':recalls,'balanced_accuracy':float(np.mean(list(recalls.values()))),'n':len(items)}

def render(doctor,out,ipa,body):
    p=subprocess.run([str(doctor),'render','speech',str(out),ipa,body],check=True,capture_output=True,text=True)
    if p.stderr.strip():raise RuntimeError(p.stderr)
    marks=[(lab,float(t)) for lab,t in re.findall(r'([^\s]+)@([\d.]+)',p.stdout)]
    if not marks:raise RuntimeError(p.stdout)
    return read_wave(out),marks

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--chimera',type=Path,required=True)
    parser.add_argument('--alignment',type=Path)
    parser.add_argument('--tsp',type=Path)
    parser.add_argument('--out',type=Path,default=Path('probe-output'))
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    templates=[]; words=[]
    for body in BODIES:
        for p,phone in PHONES.items():
            f,marks=render(args.chimera,args.out/f'{p}-abbit-{body}.wav','ˈ'+phone+'æbɪt',body)
            print(p,body,marks,flush=True)
            words.append((p,'AE',body,feature(f,marks[0][1],marks[1][1],marks[2][1])))
            for v,vowel in VOWELS.items():
                x,m=render(args.chimera,args.out/f'{p}-{v}-{body}.wav','ˈ'+phone+vowel,body)
                # Diphthongs may have further separate marks; duration cap is still valid.
                if len(m)<2:raise ValueError((p,v,m))
                end=min(len(x)/SR,m[1][1]+.1)
                templates.append((p,v,body,feature(x,m[0][1],m[1][1],end)))
    result={'synthetic_rabbit_wabbit_from_syllable_templates':evaluate(words,templates,heldout_body=True)}
    print(result,flush=True)
    if args.alignment and args.tsp:
        ph=collections.defaultdict(list); wd=collections.defaultdict(list)
        with gzip.open(args.alignment,'rt') as fi:
            for line in fi:
                id,typ,a,b,lab=line.strip().split('\t');(ph if typ=='phone' else wd)[id].append((float(a),float(b),lab))
        files={f.stem:f for f in args.tsp.rglob('*.wav')}
        human=[]
        for id,phones in ph.items():
            if id not in files:continue
            if id.startswith(('CA','CB')):continue # adult dataset only
            words_start={round(a,2) for a,b,l in wd[id]}
            x=None
            for i,(a,b,lab) in enumerate(phones[:-1]):
                c,d,v=phones[i+1];v=re.sub(r'\d','',v)
                if lab not in PHONES or round(a,2) not in words_start or v not in VOWELS or b-a<.025 or d-c<.03:continue
                if x is None:x=read_wave(files[id])
                human.append((lab,v,id,feature(x,a,b,d)))
        result['human_aligned_unknown_vowel']=evaluate(human,templates)
        result['human_aligned_known_vowel']=evaluate(human,templates,oracle_vowel=True)
    (args.out/'results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()

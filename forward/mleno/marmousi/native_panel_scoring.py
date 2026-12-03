"""Independent paired, end-to-end native scoring with no target access inside adaptation or timing."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from paired_train import atomic_json


PANELS=("test_E_exact_marmousi","train_A_exact_initial")
SUPPORT=(9,28)
WITNESS=(4,33)
WINDOWS={"full":(0,801),"early":(0,61),"multipath":(150,250),"late":(400,801),"last_half":(700,801),"at_4":(800,801)}
GUARDS=("early","early_b5","late","last_half","at_4","b5")
TOL_PP=.0005


def squared(x):
    a=np.ascontiguousarray(x).reshape(-1)
    return float(np.einsum("i,i->",a,a,dtype=np.float64))


def score_shot(directory,pressure,receiver):
    ref=np.load(directory/"pressure.npy",mmap_mode="r",allow_pickle=False)
    traces=np.load(directory/"b5.npy",mmap_mode="r",allow_pickle=False)
    if ref.shape!=pressure.shape or traces.shape!=receiver.shape:
        raise ValueError("Native truth and return shapes do not match")
    error=pressure-ref
    scores={k:[squared(error[lo:hi]),squared(ref[lo:hi])] for k,(lo,hi) in WINDOWS.items()}
    scores["b5"]=[squared(receiver-traces),squared(traces)]
    scores["early_b5"]=[squared(receiver[:61]-traces[:61]),squared(traces[:61])]
    return scores


def pooled(rows):
    pairs={k:np.sum([r[k] for r in rows],axis=0) for k in (*WINDOWS,"b5","early_b5")}
    if any(v[1]<=0 or not np.isfinite(v).all() for v in pairs.values()):
        raise ValueError("Invalid energy in native score")
    return {k:float(100*np.sqrt(v[0]/v[1])) for k,v in pairs.items()}


def decision(panels,repeats):
    reasons=[]
    comparators=[]
    for medium,results in panels.items():
        ready=results["adaptation_ready"]
        ctl=results["conventional"]
        result=ready["1"]["all38"]
        metrics=lambda y: all(result[k]<y[k] for k in ("full","multipath"))
        guards=lambda y: all(result[k]<=y[k]+TOL_PP for k in GUARDS)
        if not metrics(ctl["1"]["all38"]) or not guards(ctl["1"]["all38"]):
            reasons.append(medium+" failed paired one-step accuracy or protection")
        if not metrics(ready["0"]["all38"]):
            reasons.append(medium+" one equation step failed to improve both pooled pressure windows")
        for shot in WITNESS:
            before=ready["0"]["witness"][str(shot)]
            after=ready["1"]["witness"][str(shot)]
            if any(after[k]>=before[k] for k in ("full","multipath")):
                reasons.append(f"{medium} query shot {shot} failed to improve both pressure windows")
        # Compare the same number of corrections first. A one-vs-three result is reported as such.
        viable=[]
        for count in ("1","3"):
            base=ctl[count]
            times=zip(ready["1"]["warm_total_seconds"],base["warm_total_seconds"])
            if metrics(base["all38"]) and guards(base["all38"]) and all(x<y for x,y in times):
                viable.append(count)
        comparators.append(set(viable))
    common=set.intersection(*comparators)
    if not common:
        reasons.append("no common conventional correction count with faster end-to-end timing and better scores on both panels")
    if repeats<2:
        reasons.append("single timing repetition is descriptive only")
    return dict(passed=not reasons,selected_steps=1 if not reasons else None,
                comparable_conventional_steps=sorted(int(n) for n in common),reason=reasons)


def evaluate_panels(engine, heads, output_dir, *, repeats=2):
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    lock_ids={}
    for name,h in heads.items():
        h.eval()
        digest=sha256()
        for key,t in h.state_dict().items():
            digest.update(key.encode())
            digest.update(t.detach().cpu().contiguous().numpy().tobytes())
        lock_ids[name]=digest.hexdigest()
    atomic_json(out/"SEALED_HEADS.json",lock_ids)
    panels={}
    canonical=[("conventional",0),("adaptation_ready",0),("adaptation_ready",1),
               ("conventional",1),("conventional",3),("adaptation_ready",3)]
    # Use an ordinary non-panel shot for CUDA warmup. No evaluation reference is opened here.
    ordinary=next(iter(engine.part.train))
    smoke=engine.predict(heads["conventional"],ordinary,engine.part.train[ordinary][0],engine.zero())
    next(smoke)
    smoke.close()
    engine.sync()
    for mindex,medium in enumerate(PANELS):
        shots=list(engine.part.validation[medium])
        if sorted(shots)!=list(range(38)):
            raise ValueError("Invalid registered 38-shot panel")
        sets={name:{str(c):{} for c in (0,1,3)} for name in heads}
        panels[medium]=sets
        early_base={name:{} for name in heads}
        for rep in range(repeats):
            order=canonical if rep%2==0 else canonical[::-1]
            if mindex%2:
                order=[("conventional" if name=="adaptation_ready" else "adaptation_ready",n) for name,n in order]
            for arm,count in order:
                head=heads[arm]
                engine.sync()
                st=perf_counter()
                coef=engine.adapt(head,medium,SUPPORT,count)
                engine.sync()
                adaptation=perf_counter()-st
                digest=sha256(coef.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                records={}
                change=np.zeros((2,2),dtype=np.float64)
                inference=0.
                for shot in shots:
                    engine.sync()
                    st=perf_counter()
                    p=np.empty((801,201,201),np.float32)
                    b=np.empty((801,201),np.float32)
                    next_frame=0
                    for lo,hi,field,trace in engine.predict(head,medium,int(shot),coef):
                        if lo!=next_frame or hi<=lo or (hi-lo,201,201)!=tuple(field.shape):
                            raise ValueError("Incomplete native pressure output")
                        p[lo:hi]=field.detach().cpu().numpy()
                        b[lo:hi]=trace.detach().cpu().numpy()
                        next_frame=hi
                    engine.sync()
                    inference+=perf_counter()-st
                    if next_frame!=801:
                        raise ValueError("Missing output frames")
                    if rep==0:
                        records[str(shot)]=score_shot(engine.part.directory((medium,shot)),p,b)
                        if count==0:
                            early_base[arm][shot]=(p[:61].copy(),b[:61].copy())
                        for i,(current,original) in enumerate(zip((p[:61],b[:61]),early_base[arm][shot])):
                            change[i]+=(squared(current-original),squared(original))
                row=sets[arm][str(count)]
                if rep==0:
                    outside=[v for s,v in records.items() if int(s) not in SUPPORT]
                    row.update(all38=pooled(list(records.values())),outside36=pooled(outside),
                               witness={str(s):pooled([records[str(s)]]) for s in WITNESS},
                               warm_total_seconds=[],cold_total_seconds=[],adaptation_seconds=[],prediction_seconds=[],
                               coefficient_sha256=digest,early_prediction_change_vs_zero_percent={
                                   name:float(100*np.sqrt(num/den)) for name,(num,den) in zip(("pressure","b5"),change)})
                    atomic_json(out/f"{medium}_{arm}_{count}_energies.json",records)
                elif row["coefficient_sha256"]!=digest:
                    # A signature change must be visible even on CUDA implementations with nonatomic gradients.
                    row.setdefault("repeat_coefficient_sha256",[]).append(digest)
                row["adaptation_seconds"].append(adaptation)
                row["prediction_seconds"].append(inference)
                row["warm_total_seconds"].append(adaptation+inference)
                row["cold_total_seconds"].append(engine.load_seconds+adaptation+inference)
                row["median_total_seconds"]=median(row["warm_total_seconds"])
                atomic_json(out/"progress.json",dict(medium=medium,repetition=rep+1,arm=arm,corrections=count,
                                                    full=row["all38"]["full"],multipath=row["all38"]["multipath"],
                                                    seconds=adaptation+inference))
    result=dict(**decision(panels,repeats),summary=panels,support=list(SUPPORT),witness=list(WITNESS),
                frozen_heads=lock_ids,repetitions=repeats,load_seconds=engine.load_seconds,
                tolerance_pp=TOL_PP,timing_scope="shared model cold load separately; support plus 38 fresh encodes, full CPU pressure and receiver output; scoring excluded")
    atomic_json(out/"comparison.json",result)
    return result

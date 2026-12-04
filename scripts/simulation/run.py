"""Scan: for every frozen instance, order m=2..5 and strength, find low-energy states of J + lam*C and score them
under the original problem. One JSON per instance in results/parts (finished instances are skipped on rerun).
  python run.py [--workers 8] [--effort 1] [--limit 0] [--out results]
--effort multiplies all sweep counts (use e.g. --effort 4 --limit 10 --out results_effort4 for the convergence check)."""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np
import lib, proc

# sweeps and restarts: reference state of J (sparse, cheap) and each endpoint J + lam*C
EFFORT={64:dict(sweepsP=20000,restP=32,sweepsL=1000,restL=16),
        256:dict(sweepsP=40000,restP=32,sweepsL=2000,restL=12),
        1024:dict(sweepsP=60000,restP=32,sweepsL=3000,restL=8)}

DEADLINE=[None]
def init(deadline): DEADLINE[0]=deadline

def one(job):
    path,out,effort=job
    name=os.path.basename(path)[:-4]; dest=os.path.join(out,"parts",name+".json")
    if os.path.exists(dest): return name,0.0
    if DEADLINE[0] is not None and time.time()>DEADLINE[0]: return name,-1.0     # out of time: leave for the next call
    t=time.time(); rec=lib.load_instance(path); N=rec["N"]
    e=EFFORT.get(N,EFFORT[1024 if N>256 else 256 if N>64 else 64])
    fam,_,idx=name.split("_")
    inst,rows=proc.process(rec,N,int(e["sweepsP"]*effort),e["restP"],int(e["sweepsL"]*effort),e["restL"],
                           seed=1_000_003*int(idx)+N)
    inst.update(family=fam,N=N,idx=int(idx),seed=rec["seed"],seconds=time.time()-t,effort=effort)
    for r in rows:
        if np.isinf(r["lam"]): r["lam"]="inf"
    tmp=dest+".part"
    with open(tmp,"w") as fh: json.dump(dict(instance=inst,rows=rows),fh)
    os.replace(tmp,dest)
    return name,time.time()-t

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=max(1,(os.cpu_count() or 2)-1))
    p.add_argument("--effort",type=float,default=1.0)
    p.add_argument("--limit",type=int,default=0,help="only instances with index <= limit (0 = all)")
    p.add_argument("--sizes",type=int,nargs="+",default=None)
    p.add_argument("--time-limit",type=float,default=0,help="seconds after which no new instance is started (0 = none)")
    p.add_argument("--root",default="data/instances_n1024"); p.add_argument("--out",default="data/results_run")
    a=p.parse_args()
    os.makedirs(os.path.join(a.out,"parts"),exist_ok=True)
    names=sorted(n for n in os.listdir(a.root) if n.endswith(".npz"))
    def keep(n):
        fam,NN,idx=n[:-4].split("_")
        return (a.limit==0 or int(idx)<=a.limit) and (a.sizes is None or int(NN[1:]) in a.sizes)
    jobs=[(os.path.join(a.root,n),a.out,a.effort) for n in names if keep(n)]
    jobs.sort(key=lambda j:int(os.path.basename(j[0]).split("_")[1][1:]))        # small sizes first
    rec=lib.build("k3",16,1); proc.process(rec,16,20,2,20,2,seed=1)               # compile before forking
    t0=time.time(); left=0
    deadline=t0+a.time_limit if a.time_limit>0 else None
    with Pool(a.workers,initializer=init,initargs=(deadline,)) as pool:
        for k,(name,sec) in enumerate(pool.imap_unordered(one,jobs,chunksize=1),1):
            if sec<0: left+=1
            elif sec>0: print(f"[{k}/{len(jobs)}] {name} {sec:.0f}s  elapsed {(time.time()-t0)/60:.1f} min",flush=True)
    if left: print(f"time limit reached: {left} instances left; rerun the same command to continue")
    else: print("done:",a.out,"-> now run: python summarize.py --out",a.out)

if __name__=="__main__":
    main()

"""Order-2 catalysts on the 3-regular instances of fields_dyn20.py: same frozen instances (data/instances_fields_n20/), same rescaling, pulse,
time step and scoring. Arms: paper2 (C from J alone, order 2) and sparse2 (field-aware, no dense term, order 2; only for A > 0).
Also stored, without annealing: where the optimum of H_P + C (order 2, strength 1) sits relative to the optimum of H_P.
The summary joins these arms with the order-4 arms, the control and the uncatalysed runs of data/results_fields_dyn20/.
    python3 scripts/simulation/fields_dyn20_m2.py run [--workers 4] [--time-limit 0] [--limit 20] [--times 6 14]
    python3 scripts/simulation/fields_dyn20_m2.py summary"""
import os
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"): os.environ[_v]="1"
import argparse, glob, json, time
from multiprocessing import Pool
import numpy as np
import lib, qalib, point1lib
import fields_dyn20 as D
N=D.N; OUT=D.OUT; SUB="parts_m2"; DEADLINE=[None]; TIMES=[6,14]
def init(d,t): DEADLINE[0]=d; TIMES[:]=t
def one(job):
    idx,A=job; name=f"k3_{idx:03d}_A{A:g}"; dest=os.path.join(OUT,SUB,name+".json")
    if os.path.exists(dest): return name,0.0
    if DEADLINE[0] is not None and time.time()>DEADLINE[0]: return name,-1.0
    t=time.time(); z=np.load(os.path.join(D.DIR,f"k3_{idx:03d}.npz")); J=z["J"].copy(); h=A*z["u"]; sc=max(np.abs(h).max(),np.abs(J).max()); h=h/sc; J=J/sc
    S=point1lib.problem_setup(h,J); EP=S["EP"]; rows=[]; cats={}
    for label,V in (("paper2","V0"),("sparse2","V2")):
        if A==0.0 and V=="V2": continue
        c,C=point1lib.catalyst(h,J,V,2); cats[label]=(c,C); EC=qalib.diag_energy(N,c,C); st=point1lib.catalyst_stats(h,J,c,C)
        for T in TIMES:
            psi,_,_=qalib.anneal(N,EP,EC,T); o=point1lib.observables(np.abs(psi)**2,S); rows.append(dict(arm=label,T=T,**{k:float(o[k]) for k in D.OBS},field_share=st["frob_field_frac"],couplers=st["n_coup_cat"]))
    c,C=cats["sparse2" if A>0 else "paper2"]; h2=h+c; J2=J+C; s2=max(np.abs(h2).max(),np.abs(J2).max()); S2=point1lib.problem_setup(h2/s2,J2/s2)
    g2=qalib.spins_of(N,int(S2["gs"][0])).astype(float); d2=int(min((g2!=qalib.spins_of(N,int(x))).sum() for x in S["gs"]))
    tmp=dest+".part"
    with open(tmp,"w") as fh: json.dump(dict(family="k3",idx=idx,A=A,m=2,rows=rows,endpoint=dict(dist_to_original_optimum=d2,original_energy_ratio=float((h@g2+0.5*g2@J@g2)/S["E0"])),seconds=time.time()-t),fh)
    os.replace(tmp,dest); return name,time.time()-t
def summary():
    import pandas as pd
    pd.set_option("display.width",230); pd.set_option("display.max_rows",300); R=[]; Q=[]
    for p in sorted(glob.glob(os.path.join(OUT,SUB,"*.json"))):
        r=json.load(open(p)); Q.append(dict(idx=r["idx"],A=r["A"],order=2,**r["endpoint"]))
        for row in r["rows"]: R.append(dict(family="k3",idx=r["idx"],A=r["A"],**row))
    R=pd.DataFrame(R); R.to_csv(os.path.join(OUT,"fields_dyn20_m2_runs.csv"),index=False)
    M=pd.read_csv(os.path.join(OUT,"fields_dyn20_runs.csv")); M=M[(M.family=="k3")&M.arm.isin(["vanilla","reinforced","paper","sparse"])].replace({"arm":{"paper":"paper4","sparse":"sparse4"}})
    X=pd.concat([M,R],ignore_index=True); mean=X.groupby(["A","T","arm"])[list(D.OBS)].mean().reset_index(); mean.to_csv(os.path.join(OUT,"fields_dyn20_m2_means.csv"),index=False)
    for T in sorted(X["T"].unique()):
        print(f"\n3-regular, means over instances, T = {T}")
        for k in ("PGS","Pd2","P098"): print(k); print(mean[mean["T"]==T].pivot_table(index="A",columns="arm",values=k)[["vanilla","reinforced","paper4","sparse4","paper2","sparse2"]].round(3).to_string())
    P=X.pivot_table(index=["A","T","idx"],columns="arm",values=list(D.OBS)); Dd=[]
    for (A,T),g in P.groupby(level=[0,1]):
        a="sparse2" if A>0 else "paper2"
        for ref in ("vanilla","reinforced","paper2","sparse4","paper4"):
            if ref==a or ref not in g["PGS"] or g["PGS"][ref].isna().all(): continue
            for k in ("PGS","Pd2","P098"):
                d=(g[k][a]-g[k][ref]).dropna(); Dd.append(dict(A=A,T=T,catalyst=a,against=ref,quantity=k,mean_diff=d.mean(),sem=d.std(ddof=1)/np.sqrt(len(d)),better_in=int((d>0).sum()),n=len(d)))
    Dd=pd.DataFrame(Dd); Dd.to_csv(os.path.join(OUT,"fields_dyn20_m2_paired.csv"),index=False)
    print("\npaired differences (order-2 field-aware catalyst minus the other arm; paper2 at A = 0)"); print(Dd[Dd.quantity.isin(["PGS","P098"])].round(3).to_string(index=False))
    Q=pd.DataFrame(Q); E=pd.read_csv(os.path.join(OUT,"fields_dyn20_endpoints.csv")); E=E[(E.family=="k3")&(E.problem=="structured")].assign(order=4)[["idx","A","order","dist_to_original_optimum","original_energy_ratio"]]
    Z=pd.concat([Q,E],ignore_index=True); Z.to_csv(os.path.join(OUT,"fields_dyn20_m2_endpoints.csv"),index=False)
    print("\noptimum of H_P + C against the optimum of H_P"); print(Z.groupby(["A","order"]).agg(same_optimum=("dist_to_original_optimum",lambda x:(x==0).mean()),dist=("dist_to_original_optimum","mean"),energy_ratio=("original_energy_ratio","mean")).round(3).to_string())
def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("mode",choices=("run","summary"))
    p.add_argument("--limit",type=int,default=D.NINST); p.add_argument("--workers",type=int,default=4); p.add_argument("--time-limit",type=float,default=0); p.add_argument("--times",type=int,nargs="+",default=[6,14]); a=p.parse_args()
    os.makedirs(os.path.join(OUT,SUB),exist_ok=True)
    if a.mode=="summary": return summary()
    _,J0=qalib.make_instance("k3",8,1); h0=np.linspace(-1,1,8)
    for V in ("V0","V2"): point1lib.catalyst(h0,J0,V,2)
    qalib.anneal(8,qalib.diag_energy(8,h0,J0),None,0.5)
    jobs=[(i,A) for i in range(1,a.limit+1) for A in D.AS]; t0=time.time(); left=done=0; dl=t0+a.time_limit if a.time_limit>0 else None
    with Pool(a.workers,initializer=init,initargs=(dl,a.times)) as pool:
        for name,sec in pool.imap_unordered(one,jobs,chunksize=1):
            if sec<0: left+=1
            elif sec>0: done+=1
    print(f"{done} new, {left} left of {len(jobs)}, {time.time()-t0:.0f}s",flush=True)
if __name__=="__main__": main()

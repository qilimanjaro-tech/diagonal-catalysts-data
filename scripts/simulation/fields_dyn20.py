"""Paper pulse at 20 spins with local fields: the sparse field-aware catalyst against no catalyst, the reinforced control and
the paper catalyst.  H(s) = -(1-s) sum_i X_i + s H_P + s(1-s) C, exact state vector (2^20 states), dt = 0.05, T = 6, 14 (qalib.anneal).

Problem  H_P = sum_i h_i z_i + sum_{i<j} J_ij z_i z_j; J from the paper generator (k3: random 3-regular, sk: complete; couplings uniform,
         unit peak); h = A u with u uniform on [-1,1]; A = 0 (baseline), 0.1, 1, 10. The problem is rescaled to max(|h|,|J|) = 1,
         which only changes A = 10. Matrices and field draws are frozen in data/instances_fields_n20/ (written once by `freeze`).
Arms     vanilla     no catalyst
         reinforced  C = H_P (the paper's control)
         paper       C built from J alone, no field term (point1lib V0)
         sparse      field-aware catalyst without the dense term (point1lib V2); only for A > 0, at A = 0 it is the paper catalyst
         Path order = the paper's order for the family (k3: 4, sk: 2); catalysts at unit peak, strength 1.
Endpoint problems (plain ramp, no catalyst pulse; each rescaled to unit peak and scored against its OWN optimum):
         structured  H_P + C with the field-aware catalyst (sparse for A > 0, paper catalyst at A = 0), strength 1
         shuffled    H_P + C with every catalyst entry given a random sign (signs frozen with the instance): same sizes, no structure
         compare with `vanilla`, the plain ramp on H_P. Loop-balance metrics (loops.metrics, embedded matrix) of the three matrices are stored
         to test whether the structure is detected from the matrix alone.
Per run  probability on the optimum (PGS), within Hamming distance 2 of it (Pd2), with energy ratio E/E_opt >= 0.98, 0.95, 0.90,
         and the mean energy ratio (point1lib.observables).
    python3 scripts/simulation/fields_dyn20.py freeze
    python3 scripts/simulation/fields_dyn20.py run [--limit 20] [--workers 4] [--time-limit 0]
    python3 scripts/simulation/fields_dyn20.py summary"""
import os
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"): os.environ[_v]="1"
import argparse, glob, hashlib, json, time
from multiprocessing import Pool
import numpy as np
import lib, loops, qalib, point1lib
N=20; FAMS=("k3","sk"); AS=(0.0,0.1,1.0,10.0); TIMES=(6,14); NINST=20; DIR="data/instances_fields_n20"; OUT="data/results_fields_dyn20"; DEADLINE=[None]
OBS=("PGS","Pd2","P098","P095","P090","Emean")
def init(d): DEADLINE[0]=d
def sha(path): return hashlib.sha256(open(path,"rb").read()).hexdigest()
def freeze():
    os.makedirs(DIR,exist_ok=True); n=0
    for fam in FAMS:
        for idx in range(1,NINST+1):
            dest=os.path.join(DIR,f"{fam}_{idx:03d}.npz")
            if os.path.exists(dest): continue
            seed,J=qalib.make_instance(fam,N,idx); tmp=dest+".part.npz"
            sg=np.triu(np.random.default_rng(seed+55_000_000).choice([-1,1],size=(N+1,N+1)),1)
            np.savez_compressed(tmp,J=J,seed=seed,u=point1lib.fields_uniform(seed,N,1.0),signs=(sg+sg.T).astype(np.int8)); os.replace(tmp,dest); os.chmod(dest,0o444); n+=1
    with open(os.path.join(DIR,"SHA256SUMS"),"w") as fh:
        for p in sorted(glob.glob(os.path.join(DIR,"*.npz"))): fh.write(f"{sha(p)}  {os.path.basename(p)}\n")
    print(f"{n} instances written, {len(glob.glob(os.path.join(DIR,'*.npz')))} in {DIR}")
def one(job):
    fam,idx,A=job; name=f"{fam}_{idx:03d}_A{A:g}"; dest=os.path.join(OUT,"parts",name+".json")
    if os.path.exists(dest): return name,0.0
    if DEADLINE[0] is not None and time.time()>DEADLINE[0]: return name,-1.0
    t=time.time(); z=np.load(os.path.join(DIR,f"{fam}_{idx:03d}.npz")); J=z["J"].copy(); h=A*z["u"]; sc=max(np.abs(h).max(),np.abs(J).max()); h=h/sc; J=J/sc
    S=point1lib.problem_setup(h,J); EP=S["EP"]; m=qalib.FAMILIES[fam]["m"]; g=qalib.spins_of(N,int(S["gs"][0])).astype(float)
    arms=[("vanilla",None,None),("reinforced",EP,None)]; cats={}
    for label,V in (("paper","V0"),("sparse","V2")):
        if A==0.0 and V=="V2": continue
        c,C=point1lib.catalyst(h,J,V,m); cats[label]=(c,C); arms.append((label,qalib.diag_energy(N,c,C),point1lib.catalyst_stats(h,J,c,C)))
    Es=np.sort(EP); gap=float(Es[len(S["gs"])]-Es[0]); rows=[]
    for label,EC,st in arms:
        for T in TIMES:
            psi,_,_=qalib.anneal(N,EP,EC,T); o=point1lib.observables(np.abs(psi)**2,S)
            rows.append(dict(arm=label,T=T,**{k:float(o[k]) for k in OBS},**({} if st is None else dict(field_share=st["frob_field_frac"],couplers=st["n_coup_cat"]))))
    def lm(hh,JJ): return {k:float(v) for k,v in loops.metrics(qalib.embed(hh,JJ) if np.any(hh) else JJ).items()}
    c,C=cats["sparse" if A>0 else "paper"]; sg=z["signs"].astype(float); ends=[]; met=dict(bare=lm(h,J))
    for label,(cc,CC) in (("structured",(c,C)),("shuffled",(c*sg[:N,N],C*sg[:N,:N]))):
        h2=h+cc; J2=J+CC; s2=max(np.abs(h2).max(),np.abs(J2).max()); h2=h2/s2; J2=J2/s2; S2=point1lib.problem_setup(h2,J2); met[label]=lm(h2,J2)
        g2=qalib.spins_of(N,int(S2["gs"][0])).astype(float); d2=int(min((g2!=qalib.spins_of(N,int(x))).sum() for x in S["gs"])); E2=np.sort(S2["EP"])
        ends.append(dict(problem=label,n_optima=int(len(S2["gs"])),gap=float(E2[len(S2["gs"])]-E2[0]),dist_to_original_optimum=d2,original_energy_ratio=float((h@g2+0.5*g2@J@g2)/S["E0"])))
        for T in TIMES:
            psi,_,_=qalib.anneal(N,S2["EP"],None,T); o=point1lib.observables(np.abs(psi)**2,S2); rows.append(dict(arm=label,T=T,**{k:float(o[k]) for k in OBS}))
    tmp=dest+".part"
    with open(tmp,"w") as fh: json.dump(dict(family=fam,idx=idx,A=A,m=m,scale=float(sc),E0=float(S["E0"]),n_optima=int(len(S["gs"])),gap=gap,
                                             field_energy_share=float(abs(h@g)/(abs(h@g)+abs(0.5*g@J@g)+1e-300)),follow=float((h*g<0).mean()),endpoints=ends,loop_metrics=met,rows=rows,seconds=time.time()-t),fh)
    os.replace(tmp,dest); return name,time.time()-t
def summary():
    import pandas as pd
    pd.set_option("display.width",230); pd.set_option("display.max_rows",400); R=[]; I=[]
    for p in sorted(glob.glob(os.path.join(OUT,"parts","*.json"))):
        r=json.load(open(p)); I.append({k:r[k] for k in ("family","idx","A","m","scale","E0","n_optima","gap","field_energy_share","follow")})
        for row in r["rows"]: R.append(dict(family=r["family"],idx=r["idx"],A=r["A"],**row))
    L=[]; Q=[]
    for p in sorted(glob.glob(os.path.join(OUT,"parts","*.json"))):
        r=json.load(open(p))
        for k,v in r["loop_metrics"].items(): L.append(dict(family=r["family"],idx=r["idx"],A=r["A"],problem=k,**v))
        for e in r["endpoints"]: Q.append(dict(family=r["family"],idx=r["idx"],A=r["A"],**e))
    L=pd.DataFrame(L); Q=pd.DataFrame(Q); L.to_csv(os.path.join(OUT,"fields_dyn20_loops.csv"),index=False); Q.to_csv(os.path.join(OUT,"fields_dyn20_endpoints.csv"),index=False)
    R=pd.DataFrame(R); I=pd.DataFrame(I); R.to_csv(os.path.join(OUT,"fields_dyn20_runs.csv"),index=False); I.to_csv(os.path.join(OUT,"fields_dyn20_instances.csv"),index=False)
    print("instances"); print(I.groupby(["family","A"]).agg(n=("idx","count"),field_energy_share=("field_energy_share","mean"),follow=("follow","mean"),gap=("gap","median"),n_optima=("n_optima","mean")).round(3).to_string())
    M=R.groupby(["family","A","T","arm"])[list(OBS)].mean().reset_index(); M.to_csv(os.path.join(OUT,"fields_dyn20_means.csv"),index=False)
    for T in TIMES:
        print(f"\nmeans over instances, T = {T}"); print(M[M["T"]==T].drop(columns="T").round(3).to_string(index=False))
    P=R.pivot_table(index=["family","A","T","idx"],columns="arm",values=list(OBS)); D=[]
    for (fam,A,T),g in P.groupby(level=[0,1,2]):
        best="sparse" if A>0 else "paper"
        for a,ref in [(best,x) for x in ("vanilla","reinforced","paper") if x!=best]+[("structured","vanilla"),("structured","shuffled")]:
            for k in ("PGS","Pd2","P098","P095","Emean"):
                d=(g[k][a]-g[k][ref]).dropna(); D.append(dict(family=fam,A=A,T=T,catalyst=a,against=ref,quantity=k,mean_diff=d.mean(),sem=d.std(ddof=1)/np.sqrt(len(d)),better_in=int((d>0).sum()),n=len(d)))
    D=pd.DataFrame(D); D.to_csv(os.path.join(OUT,"fields_dyn20_paired.csv"),index=False)
    print("\npaired differences at T = 14 (first arm minus second; at A = 0 the field-aware catalyst is the paper catalyst)"); print(D[(D["T"]==14)&D.quantity.isin(["PGS","Pd2","P098"])].round(3).to_string(index=False))
    print("\nendpoint problems: distance of their optimum to the optimum of H_P and its energy ratio under H_P"); print(Q.groupby(["family","A","problem"]).agg(same_optimum=("dist_to_original_optimum",lambda x:(x==0).mean()),dist=("dist_to_original_optimum","mean"),energy_ratio=("original_energy_ratio","mean"),gap=("gap","median"),n_optima=("n_optima","mean")).round(3).to_string())
    W=L.pivot_table(index=["family","A","idx"],columns="problem",values=["B3","B4","B5"]); det=[]
    for (fam,A),g in W.groupby(level=[0,1]):
        r=dict(family=fam,A=A,n=len(g))
        for k in ("B3","B4","B5"):
            r.update({f"{k}_bare":g[k]["bare"].mean(),f"{k}_structured":g[k]["structured"].mean(),f"{k}_shuffled":g[k]["shuffled"].mean(),f"{k}_above_shuffled":float((g[k]["structured"]>g[k]["shuffled"]).mean()),f"{k}_above_bare":float((g[k]["structured"]>g[k]["bare"]).mean())})
        det.append(r)
    det=pd.DataFrame(det); det.to_csv(os.path.join(OUT,"fields_dyn20_detect.csv"),index=False); print("\nloop balance of the embedded matrix (mean) and share of instances where the structured matrix scores above the control"); print(det.round(3).to_string(index=False))
    X=R[(R["T"]==14)&R.arm.isin(["vanilla","structured","shuffled"])].assign(problem=lambda d:d.arm.replace({"vanilla":"bare"})).merge(L,on=["family","idx","A","problem"]); cor=[]
    for (fam,A),g in X.groupby(["family","A"]):
        cor.append(dict(family=fam,A=A,matrices=len(g),**{f"rank_corr_PGS_{k}":float(np.corrcoef(g.PGS.rank(),g[k].rank())[0,1]) for k in ("B3","B4","B5") if g[k].notna().all()}))
    cor=pd.DataFrame(cor); cor.to_csv(os.path.join(OUT,"fields_dyn20_detect_corr.csv"),index=False); print("\nrank correlation between the loop balance and PGS at T = 14 over the bare, structured and shuffled matrices"); print(cor.round(3).to_string(index=False))
def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("mode",choices=("freeze","run","summary"))
    p.add_argument("--limit",type=int,default=NINST); p.add_argument("--workers",type=int,default=4); p.add_argument("--time-limit",type=float,default=0); a=p.parse_args(); os.makedirs(os.path.join(OUT,"parts"),exist_ok=True)
    if a.mode=="freeze": return freeze()
    if a.mode=="summary": return summary()
    _,J0=qalib.make_instance("k3",8,1); h0=np.linspace(-1,1,8)
    for V in ("V0","V2"): point1lib.catalyst(h0,J0,V,2)
    qalib.anneal(8,qalib.diag_energy(8,h0,J0),None,0.5)                                                   # compile before forking
    jobs=[(f,i,A) for i in range(1,a.limit+1) for f in FAMS for A in AS]; t0=time.time(); left=done=0; dl=t0+a.time_limit if a.time_limit>0 else None
    with Pool(a.workers,initializer=init,initargs=(dl,)) as pool:
        for name,sec in pool.imap_unordered(one,jobs,chunksize=1):
            if sec<0: left+=1
            elif sec>0: done+=1
    print(f"{done} new, {left} left of {len(jobs)}, {time.time()-t0:.0f}s",flush=True)
if __name__=="__main__": main()

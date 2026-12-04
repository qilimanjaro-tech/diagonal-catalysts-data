import numpy as np, lib
from exact import LAMS

def process(rec,N,sweepsP,restP,sweepsL,restL,seed):
    """One instance: reference state of J, then for every order and strength the best states of J+lam*C.
    Energies are original-problem energies E_P unless named otherwise. Reference is updated at summary time
    with the lowest E_P seen anywhere for the instance (ref_candidate)."""
    J=rec["J"]; cJ=lib.csr(J)
    g,Eg,_=lib.solve(cJ,N,sweepsP,restP,seed)
    nJ=np.sqrt(0.5*(cJ[2]**2).sum())
    inst=dict(E_sa=Eg,score_bare=lib.shell_score(J,cJ,g),rmsJ=nJ)
    rows=[]; ref=Eg
    for m in lib.ORDERS:
        C=rec[f"C{m}"]; rC=np.sqrt(0.5*(C**2).sum())/nJ
        for li,lam in enumerate(LAMS):
            W=C if np.isinf(lam) else J+lam*C
            cW=lib.csr(W)
            zr,Er,runs=lib.solve(cW,N,sweepsL,restL,seed+100000*m+1000*li)          # random restarts only
            zq,Eq,_=lib.quench(cW,g)                                                 # descent from reference
            z,Ez=(zr,Er) if Er<=Eq else (zq,Eq)
            fJ=lib._fields(cJ[0],cJ[1],cJ[2],z)
            EPz=0.5*np.dot(z,fJ)
            zrep,EPrep,nflip=lib.quench(cJ,z)
            EP_runs=np.array([lib.energy(cJ,s) for _,s in runs])
            ref=min(ref,EPrep,EP_runs.min())
            rows.append(dict(m=m,lam=lam,rms_ratio=rC,E_comb=Ez,EP_best=EPz,EP_best_restarts=lib.energy(cJ,zr),
                             EP_mean_restarts=EP_runs.mean(),EP_repaired=EPrep,repair_flips=nflip,
                             frac_unstable=float((z*fJ>1e-12).mean()),dist=lib.dist(z,g)/N,
                             from_reference=int(Eq<Er),score_comb=lib.shell_score(W,cW,z),
                             score_comb_about_ref=lib.shell_score(W,cW,g),
                             beta=rec[f"beta{m}"],kappa=rec[f"kappa{m}"]))
    inst["E_ref"]=ref
    return inst,rows

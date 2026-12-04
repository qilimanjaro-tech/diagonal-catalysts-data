"""Large-N test: catalyst endpoint optimum quality under the original problem.
Instances come from the shipped generator (gen_src/qalib.py, gen_src/point1lib.py, unmodified copies)."""
import os, sys
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),"gen_src"))
import numpy as np
from math import comb
from numba import njit
import qalib, point1lib

ORDERS=(2,3,4,5)

def build(family, N, idx):
    """J and projected, unit-peak C_m (m=2..5) exactly as the shipped build_targets.py; also raw peak and beta."""
    seed, J = qalib.make_instance(family, N, idx)
    rec={"J":J,"seed":seed}
    iu=np.triu_indices(N,1); j=J[iu]
    for m in ORDERS:
        raw,count=point1lib.paths_raw(J,m)
        c=raw[iu]; beta=(c@j)/(j@j); res=c-beta*j
        rec[f"C{m}"]=qalib.project_normalise(raw,J)
        rec[f"paths{m}"]=count; rec[f"beta{m}"]=beta; rec[f"kappa{m}"]=np.max(np.abs(res))
    return rec

def csr(W):
    n=W.shape[0]; rows,cols=np.nonzero(W)
    indptr=np.zeros(n+1,np.int64); np.add.at(indptr,rows+1,1); indptr=np.cumsum(indptr)
    return indptr, cols.astype(np.int64), W[rows,cols].astype(np.float64)

@njit(cache=True)
def _fields(indptr,indices,data,s):
    n=len(s); f=np.zeros(n)
    for i in range(n):
        a=0.0
        for p in range(indptr[i],indptr[i+1]): a+=data[p]*s[indices[p]]
        f[i]=a
    return f

@njit(cache=True)
def _quench(indptr,indices,data,s,f):
    n=len(s); nflip=0; moved=True
    while moved:
        moved=False
        for i in range(n):
            if s[i]*f[i] > 1e-12:          # dE = -2 s f < 0
                s[i]=-s[i]; nflip+=1; moved=True
                si=s[i]
                for p in range(indptr[i],indptr[i+1]): f[indices[p]]+=2.0*data[p]*si
    return nflip

@njit(cache=True)
def sa(indptr,indices,data,n,nsweeps,T0,T1,seed):
    """Single-spin Metropolis annealing, geometric temperature, then zero-temperature descent.
    Energy E(s)=sum_{i<j} W_ij s_i s_j = 0.5 * s.f, f=W s."""
    np.random.seed(seed)
    s=np.ones(n)
    for i in range(n):
        if np.random.random()<0.5: s[i]=-1.0
    f=_fields(indptr,indices,data,s)
    ratio=(T1/T0)**(1.0/max(nsweeps-1,1)); T=T0
    for sw in range(nsweeps):
        for i in range(n):
            dE=-2.0*s[i]*f[i]
            if dE<=0.0 or np.random.random()<np.exp(-dE/T):
                s[i]=-s[i]; si=s[i]
                for p in range(indptr[i],indptr[i+1]): f[indices[p]]+=2.0*data[p]*si
        T*=ratio
    _quench(indptr,indices,data,s,f)
    E=0.0
    for i in range(n): E+=s[i]*f[i]      # no np.dot inside compiled code: that would require scipy
    return s, 0.5*E

def quench(c,s):
    s=s.copy(); f=_fields(c[0],c[1],c[2],s); nf=_quench(c[0],c[1],c[2],s,f)
    return s,0.5*np.dot(s,f),nf

def energy(c,s): return 0.5*np.dot(s,_fields(c[0],c[1],c[2],s))

def tscale(c,n):
    return np.sqrt((c[2]**2).sum()/n)          # rms of the field a spin feels

def solve(c,n,nsweeps,restarts,seed,extra=()):
    """Best of `restarts` anneals plus descents from the states in `extra`. Returns best state, energy, all states."""
    F=tscale(c,n); out=[]
    for r in range(restarts):
        s,E=sa(c[0],c[1],c[2],n,nsweeps,2.0*F,0.03*F,seed+r)
        out.append((E,s))
    for s0 in extra:
        s,E,_=quench(c,s0); out.append((E,s))
    b=min(range(len(out)),key=lambda t:out[t][0])
    return out[b][1],out[b][0],out[:restarts]

def mu(n,d,k):
    return sum((-1)**j*comb(k,j)*comb(n-k,d-j) for j in range(0,min(k,d)+1) if n-k>=d-j>=0)/comb(n,d)

def shell_score(W,c,s,dmax=7):
    """Mean over d=1..dmax of [1-(mean_{d+1}-mean_d)/(sd_d+sd_{d+1})]_+ about state s (Theorem 1, exact)."""
    n=len(s); f=_fields(c[0],c[1],c[2],s)
    B=0.5*np.dot(s,f); R=np.dot(f,f); SW=0.5*(c[2]**2).sum()
    mean=np.zeros(dmax+2); sd=np.zeros(dmax+2)
    for d in range(1,dmax+2):
        m2,m4=mu(n,d,2),mu(n,d,4)
        mean[d]=m2*B
        sd[d]=np.sqrt(max((1-2*m2+m4)*SW+(m2-m4)*R+(m4-m2**2)*B*B,0.0))
    ov=[max(0.0,1-(mean[d+1]-mean[d])/(sd[d]+sd[d+1])) for d in range(1,dmax+1)]
    return float(np.mean(ov))

def dist(a,b):
    d=int((a!=b).sum()); return min(d,len(a)-d)

# ----------------------------------------------------------------------------- frozen instances on disk
FAMILIES=("k3","k4","k5")
SIZES=(64,256,1024)

def inst_path(root,family,N,idx):
    return os.path.join(root,f"{family}_N{N}_{idx:03d}.npz")

def save_instance(path,rec,N):
    """Upper-triangle nonzeros (row, col, value) of J and C2..C5, float64, plus seed, path counts, beta, raw peak."""
    iu=np.triu_indices(N,1); out={"N":N,"seed":rec["seed"]}
    for key in ("J",)+tuple(f"C{m}" for m in ORDERS):
        v=rec[key][iu]; nz=np.flatnonzero(v)
        out[key+"_r"]=iu[0][nz].astype(np.int16); out[key+"_c"]=iu[1][nz].astype(np.int16); out[key+"_v"]=v[nz]
    for m in ORDERS:
        for k in ("paths","beta","kappa"): out[f"{k}{m}"]=rec[f"{k}{m}"]
    tmp=path+".part.npz"; np.savez_compressed(tmp,**out); os.replace(tmp,path); os.chmod(path,0o444)

def load_instance(path):
    z=np.load(path); N=int(z["N"]); rec={"seed":int(z["seed"]),"N":N}
    for key in ("J",)+tuple(f"C{m}" for m in ORDERS):
        W=np.zeros((N,N)); r=z[key+"_r"].astype(np.int64); c=z[key+"_c"].astype(np.int64)
        W[r,c]=z[key+"_v"]; rec[key]=W+W.T
    for m in ORDERS:
        for k in ("paths","beta","kappa"): rec[f"{k}{m}"]=float(z[f"{k}{m}"])
    return rec

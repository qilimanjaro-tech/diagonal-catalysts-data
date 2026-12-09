"""T = 2 for every arm of fields_dyn20.py and fields_dyn20_m2.py (same frozen instances and code, only the anneal time changes).
Parts and tables go to data/results_fields_dyn20_T2/.   python3 scripts/simulation/fields_dyn20_T2.py [--workers 4] [--time-limit 0]"""
import os, sys, time, argparse
from multiprocessing import Pool
import numpy as np
import fields_dyn20 as D, fields_dyn20_m2 as M2
import qalib, point1lib
OUT="data/results_fields_dyn20_T2"; D.OUT=OUT; M2.OUT=OUT; D.TIMES=(2,); M2.TIMES[:]=[2]
def main():
    p=argparse.ArgumentParser(); p.add_argument("--workers",type=int,default=4); p.add_argument("--time-limit",type=float,default=0); a=p.parse_args()
    for sub in ("parts",M2.SUB): os.makedirs(os.path.join(OUT,sub),exist_ok=True)
    _,J0=qalib.make_instance("k3",8,1); h0=np.linspace(-1,1,8)
    for V in ("V0","V2"): point1lib.catalyst(h0,J0,V,2)
    qalib.anneal(8,qalib.diag_energy(8,h0,J0),None,0.5); t0=time.time(); dl=t0+a.time_limit if a.time_limit>0 else None; left=done=0
    with Pool(a.workers,initializer=D.init,initargs=(dl,)) as pool:
        for name,sec in pool.imap_unordered(D.one,[(f,i,A) for i in range(1,D.NINST+1) for f in D.FAMS for A in D.AS],chunksize=1):
            left+=sec<0; done+=sec>0
    with Pool(a.workers,initializer=M2.init,initargs=(dl,[2])) as pool:
        for name,sec in pool.imap_unordered(M2.one,[(i,A) for i in range(1,D.NINST+1) for A in D.AS],chunksize=1):
            left+=sec<0; done+=sec>0
    print(f"{done} new, {left} left, {time.time()-t0:.0f}s",flush=True)
if __name__=="__main__": main()

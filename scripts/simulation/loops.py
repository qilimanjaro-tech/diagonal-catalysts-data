"""Loop-balance metrics of a symmetric zero-diagonal coupling matrix W (energy sum_{i<j} W_ij z_i z_j).
A loop of length L is unfrustrated when prod(-W_e) > 0.  S_L = sum over closed simple L-loops of prod(W_e)
(each loop counted 2L times), from matrix products only."""
import numpy as np

def simple_loop_sums(W):
    W2=W@W; D=np.diag(W2).copy()
    T3=float((W*W2).sum())
    S4=float((W2*W2).sum()-2*(D*D).sum()+(W**4).sum())
    W3=W2@W
    S5=float((W2*W3).sum()-5*((W*W2).sum(1)*D).sum()+5*((W**3)*W2).sum())
    return T3,S4,S5,float(D.sum())

def metrics(W):
    """B_L in [-1,1]: share of loop weight that is unfrustrated minus frustrated (nan without loops).
    l_L: signed loop weight per spin in units of (mean squared row norm)^(L/2); zero for a tree."""
    N=W.shape[0]
    T3,S4,S5,tr2=simple_loop_sums(W); A3,A4,A5,_=simple_loop_sums(np.abs(W))
    s=tr2/N; out={}
    for L,S,A in ((3,T3,A3),(4,S4,A4),(5,S5,A5)):
        sg=(-1)**L
        out[f"B{L}"]=sg*S/A if A>1e-12*max(1.0,tr2) else float("nan")
        out[f"l{L}"]=sg*S/N/s**(L/2)
    return out

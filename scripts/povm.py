import numpy as np, sys, math
from scipy.optimize import minimize
from multiprocessing import Pool
from rr3 import S_of, build
def mk(x,n,d,r):
    Bs=x.reshape(n,d,r); T=sum(B@B.T for B in Bs)
    w,U=np.linalg.eigh(T); Ti=U@np.diag(w**-0.5)@U.T
    return [n*(Ti@B)@(Ti@B).T for B in Bs]
def obj(x,n,m,d,r,masks):
    As=mk(x,n,d,r); S=S_of(As,m,masks); S=(S+S.T)/2
    return np.linalg.eigvalsh(S)[0]/math.perm(n,m)
def run(a):
    n,m,d,r,seed=a; masks=build(n,m); rng=np.random.default_rng(seed)
    best=(1,None)
    x0=rng.standard_normal(n*d*r)
    res=minimize(obj,x0,args=(n,m,d,r,masks),method='L-BFGS-B',options={'maxiter':4000})
    return res.fun,seed,res.x
if __name__=="__main__":
    n,m,d,r,nt=map(int,sys.argv[1:6])
    with Pool(16) as p: res=p.map(run,[(n,m,d,r,s) for s in range(nt)])
    res.sort(key=lambda t:t[0]); print(n,m,d,r,"best",res[0][0],[round(t[0],4) for t in res[:4]],flush=True)
    np.save(f"povm_{n}_{m}_{d}_{r}.npy",res[0][2])

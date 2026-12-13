import numpy as np, sys, math
from scipy.optimize import minimize
from multiprocessing import Pool
def popc(x): return bin(x).count('1')
def build(n,m):
    masks=[mk for mk in sorted(range(1<<n),key=popc) if popc(mk)<=m]
    return masks
def S_of(As,m,masks):
    n=len(As); d=As[0].shape[0]
    F={0:np.eye(d)}; out=np.zeros((d,d))
    for mk in masks[1:]:
        M=np.zeros((d,d))
        for i in range(n):
            if mk>>i&1: M+=F[mk^(1<<i)]@As[i]
        F[mk]=M
        if popc(mk)==m: out+=M
    return out
def fg(x,n,m,d,side,masks):
    Bs=x.reshape(n,d,d); As=[B@B.T for B in Bs]
    S=S_of(As,m,masks); S=(S+S.T)/2
    T=sum(As)/n
    et,Ut=np.linalg.eigh(T); lt=et[-1]; u=Ut[:,-1]
    es,Us=np.linalg.eigh(S)
    if side=='lo': lam=es[0]; v=Us[:,0]
    else: lam=-es[-1]; v=Us[:,-1]
    sgn=1 if side=='lo' else -1
    Lv={0:v.copy()}; Rv={0:v.copy()}
    for mk in masks[1:]:
        if popc(mk)>m-1: break
        l=np.zeros(d); r=np.zeros(d)
        for i in range(n):
            if mk>>i&1:
                l+=Lv[mk^(1<<i)]@As[i]; r+=As[i]@Rv[mk^(1<<i)]
        Lv[mk]=l; Rv[mk]=r
    G=[np.zeros((d,d)) for _ in range(n)]
    full=(1<<n)-1
    for L in Lv:
        k=popc(L); comp=full^L
        R=comp
        while True:
            if popc(R)==m-1-k:
                rest=comp^R
                O=np.outer(Lv[L],Rv[R])
                for i in range(n):
                    if rest>>i&1: G[i]+=O
            if R==0: break
            R=(R-1)&comp
    c=math.perm(n,m)
    f=lam/lt**m/c
    grad=[]
    for i in range(n):
        dl=sgn*(G[i]+G[i].T)/2   # d lam / dA_i
        dlt=np.outer(u,u)/n
        dA=(dl/lt**m - m*lam/lt**(m+1)*dlt)/c
        grad.append(2*dA@Bs[i])
    return f,np.concatenate([g.ravel() for g in grad])
def run(args):
    n,m,d,side,seed=args
    masks=build(n,m)
    rng=np.random.default_rng(seed)
    x0=rng.standard_normal(n*d*d)
    r=minimize(fg,x0,args=(n,m,d,side,masks),jac=True,method='L-BFGS-B',options={'maxiter':20000,'maxfun':10**6})
    np.save(f"x_{n}_{m}_{d}_{side}_{seed}.npy",r.x)
    return r.fun, seed
if __name__=="__main__":
    n,m,d,ntr=map(int,sys.argv[1:5]); side=sys.argv[5]
    if len(sys.argv)>6:  # grad check
        masks=build(n,m); x=np.random.default_rng(1).standard_normal(n*d*d)
        f,g=fg(x,n,m,d,side,masks); e=np.zeros_like(x); e[3]=1e-6
        print(g[3],(fg(x+e,n,m,d,side,masks)[0]-fg(x-e,n,m,d,side,masks)[0])/2e-6); sys.exit()
    with Pool(16) as p:
        res=p.map(run,[(n,m,d,side,s) for s in range(ntr)])
    res.sort()
    print(n,m,d,side,"best",res[0][0],"seed",res[0][1],"top5",[round(r[0],5) for r in res[:5]],flush=True)

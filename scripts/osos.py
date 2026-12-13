# S_n-orbit-reduced NC-SOS (Helton-Klep-McCullough degree-bounded Positivstellensatz) for Recht-Re
import numpy as np, itertools, sys, math, time
import scipy.sparse as sp, cvxpy as cp
def relabel(seq, fixed=()):
    mp={}; out=[]
    for x in seq:
        if x in fixed: out.append(x); continue
        if x not in mp: mp[x]=len(mp)
        out.append(mp[x])
    return tuple(out)
def basis(n,d):
    B=[()]
    for k in range(1,d+1): B+=list(itertools.product(range(n),repeat=k))
    return B
class Problem:
    def __init__(s,n,m):
        s.n,s.m=n,m; s.d=m//2; s.B=basis(n,s.d); s.N=len(s.B); s.idx={w:k for k,w in enumerate(s.B)}
        s.par={}
        def key(kind,a,b):
            if kind=='X':  # Y_0 entry (letter 0 in middle) -- general i handled by relabel with i first
                k1=('X',len(a),len(b),relabel((0,)+a+b)); k2=('X',len(b),len(a),relabel((0,)+b+a))
            else:
                k1=('S',len(a),len(b),relabel(a+b)); k2=('S',len(b),len(a),relabel(b+a))
            return min(k1,k2)
        s.key=key
        def pid(k):
            if k not in s.par: s.par[k]=len(s.par)
            return s.par[k]
        s.pid=pid
        # Gram maps for Y0 and Ys
        N=s.N; s.G0=np.zeros((N,N),dtype=int); s.GS=np.zeros((N,N),dtype=int)
        for i,a in enumerate(s.B):
            for j,b in enumerate(s.B):
                s.G0[i,j]=pid(key('X',a,b)); s.GS[i,j]=pid(key('S',a,b))
        # word orbit reps
        reps={}
        for L in range(0,2*s.d+2):
            for w in itertools.product(range(min(n,L) if L else 1),repeat=L):
                if relabel(w)!=w: continue
                if len(set(w))>n: continue
                r=min(w,relabel(tuple(reversed(w))))
                reps[r]=1
        s.reps=list(reps)
        rows=[];cols=[];vals=[]
        d=s.d
        def ykey_i(i,a,b):  # Y_i[a,b] -> relabel so that i becomes 0
            return s.pid(key('X',*swapi(i,a,b)))
        def swapi(i,a,b):
            f=lambda x: 0 if x==i else (i if x==0 else x)
            return tuple(map(f,a)),tuple(map(f,b))
        for r,w in enumerate(s.reps):
            L=len(w)
            for k in range(L):
                a=tuple(reversed(w[:k])); b=w[k+1:]
                if len(a)<=d and len(b)<=d:
                    rows+= [r,r]; cols+=[ykey_i(w[k],a,b), s.pid(key('S',a,b))]; vals+=[1,-1]
            for k in range(L+1):
                a=tuple(reversed(w[:k])); b=w[k:]
                if len(a)<=d and len(b)<=d:
                    rows.append(r); cols.append(s.pid(key('S',a,b))); vals.append(n)
        s.P=len(s.par)
        s.M=sp.coo_matrix((vals,(rows,cols)),shape=(len(s.reps),s.P)).tocsr()
        s.M.sum_duplicates()
        s.e0=np.array([1.0 if len(w)==0 else 0.0 for w in s.reps])
        s.top=np.array([1.0 if (len(w)==m and len(set(w))==m) else 0.0 for w in s.reps])
    def gram(s,p,G):
        return p[G]
def solve(n,m,side,lam_fixed=None,tight=False,verbose=False):
    pr=Problem(n,m); N=pr.N
    p=cp.Variable(pr.P); lam=cp.Variable()
    sg=1.0 if side=='lo' else -1.0
    def mat(G):
        rows=np.arange(N*N); Pm=sp.csr_matrix((np.ones(N*N),(rows,G.ravel())),shape=(N*N,pr.P))
        return cp.reshape(Pm@p,(N,N),order='C')
    Y0=mat(pr.G0); YS=mat(pr.GS)
    cons=[pr.M@p==sg*pr.top+lam*pr.e0]
    if lam_fixed is None:
        cons+=[Y0>>0,YS>>0]; obj=cp.Minimize(lam)
    else:
        t=cp.Variable(); cons+=[lam==lam_fixed]
        one=np.ones(N)
        if tight:
            cons+=[Y0@one==0, Y0+np.outer(one,one)/N>>t*np.eye(N), YS>>t*np.eye(N)]
        else:
            cons+=[Y0>>t*np.eye(N), YS>>t*np.eye(N)]
        cons+=[t<=1]; obj=cp.Maximize(t)
    prob=cp.Problem(obj,cons); t0=time.time()
    prob.solve(solver=cp.CLARABEL,verbose=verbose)
    return pr, lam.value, p.value, time.time()-t0, (t.value if lam_fixed is not None else None)
if __name__=="__main__":
    n,m=int(sys.argv[1]),int(sys.argv[2]); side=sys.argv[3]
    pr,l,pv,tt,_=solve(n,m,side)
    print(n,m,side,"params",pr.P,"wordreps",len(pr.reps),"N",pr.N,"lambda*",l,"ratio",l/math.perm(n,m),"time",round(tt,1),flush=True)

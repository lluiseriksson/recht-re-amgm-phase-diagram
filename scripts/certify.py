import numpy as np, sys, math, json, time
import flint
from osos import solve, Problem
Q=flint.fmpq
def ldl_pd(rows):
    n=len(rows); A=[list(r) for r in rows]
    for k in range(n):
        p=A[k][k]
        if p<=0: return False,k
        rk=A[k]
        for i in range(k+1,n):
            f=A[i][k]
            if f!=0:
                f=f/p; ri=A[i]
                for j in range(k+1,n): ri[j]-=f*rk[j]
    return True,n
def exact_cert(n,m,side,tight,D=2**24):
    lamv=math.perm(n,m)
    try:
        pr,_,pv,tt,t=solve(n,m,side,lam_fixed=lamv,tight=tight)
    except Exception as e:
        print("margin solve failed; fallback to min-lambda interior point",flush=True)
        pr,_,pv,tt,t=solve(n,m,side)
    print("margin t =",t,"solve time",round(tt,1),flush=True)
    N=pr.N; P=pr.P; sg=1 if side=='lo' else -1
    # constraint rows over Q
    Mc=pr.M.tocoo(); R=len(pr.reps)
    rows=[[Q(0)]*P for _ in range(R)]
    for i,j,v in zip(Mc.row,Mc.col,Mc.data): rows[i][j]+=Q(int(v))
    rhs=[Q(sg*int(pr.top[r])+lamv*int(pr.e0[r])) for r in range(R)]
    if tight:
        for a in range(N):
            row=[Q(0)]*P
            for b in range(N): row[pr.G0[a,b]]+=1
            rows.append(row); rhs.append(Q(0))
    C=flint.fmpq_mat(len(rows),P+1,[x for r,c in zip(rows,rhs) for x in r+[c]])
    Rr,rank=C.rref()
    Rm=flint.fmpq_mat(rank,P,[Rr[i,j] for i in range(rank) for j in range(P)])
    rv=flint.fmpq_mat(rank,1,[Rr[i,P] for i in range(rank)])
    # check consistency: no row 0=nonzero
    for i in range(rank):
        assert any(Rr[i,j]!=0 for j in range(P)), "inconsistent"
    p0=flint.fmpq_mat(P,1,[Q(int(round(x*D)),D) for x in pv])
    corr=Rm.transpose()*((Rm*Rm.transpose()).solve(rv-Rm*p0))
    p=p0+corr
    pe=[p[i,0] for i in range(P)]
    print("rank",rank,"max correction",max(abs(float(corr[i,0].p)/float(corr[i,0].q)) for i in range(P)),flush=True)
    # verify constraints exactly
    for r,c in zip(rows,rhs): assert sum((a*b for a,b in zip(r,pe)),Q(0))==c
    Y0=[[pe[pr.G0[a,b]] for b in range(N)] for a in range(N)]
    YS=[[pe[pr.GS[a,b]] for b in range(N)] for a in range(N)]
    if tight:
        Y0t=[[Y0[a][b]+Q(1,N) for b in range(N)] for a in range(N)]
    else: Y0t=Y0
    t1=time.time(); ok0=ldl_pd(Y0t); okS=ldl_pd(YS)
    print(n,m,side,"tight" if tight else "", "Y0 PD:",ok0,"YS PD:",okS,"ldl time",round(time.time()-t1,1),flush=True)
    cert={"n":n,"m":m,"side":side,"tight":tight,"lambda":lamv,"params":[str(x) for x in pe],
          "keys":[repr(k) for k,_ in sorted(pr.par.items(),key=lambda kv:kv[1])]}
    json.dump(cert,open(f"cert_{n}_{m}_{side}.json","w"))
    return ok0[0] and okS[0]
if __name__=="__main__":
    n,m=int(sys.argv[1]),int(sys.argv[2]); side=sys.argv[3]; tight=len(sys.argv)>4
    print("RESULT",exact_cert(n,m,side,tight))

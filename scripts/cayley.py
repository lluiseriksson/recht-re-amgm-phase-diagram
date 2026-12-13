import numpy as np, sys, math, json
from fractions import Fraction as Fr
import flint
from povm import mk
from rr3 import S_of, build
Q=flint.fmpq
def ratmat(M,den): return flint.fmpq_mat([[Q(int(round(x*den)),den) for x in r] for r in M])
SEED=0
def run(n,m,d,r,den):
    x=np.load(f"povm_{n}_{m}_{d}_{r}.npy"); Bs=x.reshape(n,d,r)
    T=sum(B@B.T for B in Bs); w,U=np.linalg.eigh(T); Ti=U@np.diag(w**-0.5)@U.T
    Uf=np.hstack([Ti@B for B in Bs])  # d x R orthonormal rows
    R=n*r
    # complete to orthogonal
    Qm,_=np.linalg.qr(np.vstack([Uf,np.random.default_rng(SEED).standard_normal((R-d,R))]).T)
    O=Qm.T; O[:d]=Uf  # rows orthonormal; fix sign consistency
    O[d:]=Qm.T[d:]
    # ensure I+O invertible
    if np.linalg.det(O)<0: O[-1]*=-1
    K=np.linalg.solve(np.eye(R)+O, np.eye(R)-O)  # Cayley: O=(I-K)(I+K)^-1 -> K=(I+O)^-1(I-O)
    K=(K-K.T)/2
    Kq=ratmat(K,den); Kq=(Kq-Kq.transpose())*Q(1,2)
    I=flint.fmpq_mat(R,R,[1 if i==j else 0 for i in range(R) for j in range(R)])
    Oq=(I-Kq)*(I+Kq).inv()
    Uq=flint.fmpq_mat(d,R,[Oq[i,j] for i in range(d) for j in range(R)])
    assert Uq*Uq.transpose()==flint.fmpq_mat(d,d,[1 if i==j else 0 for i in range(d) for j in range(d)])
    Cs=[flint.fmpq_mat(d,r,[Uq[i,k*r+j] for i in range(d) for j in range(r)]) for k in range(n)]
    As=[C*C.transpose()*n for C in Cs]
    masks=build(n,m); Id=flint.fmpq_mat(d,d,[1 if i==j else 0 for i in range(d) for j in range(d)])
    F={0:Id}; S=flint.fmpq_mat(d,d)
    for mk_ in masks[1:]:
        M=flint.fmpq_mat(d,d)
        for i in range(n):
            if mk_>>i&1: M=M+F[mk_^(1<<i)]*As[i]
        F[mk_]=M
        if bin(mk_).count('1')==m: S=S+M
    Sf=np.array([[int(S[i,j].p)/int(S[i,j].q) for j in range(d)] for i in range(d)])
    ev,V=np.linalg.eigh(Sf); v=V[:,0]
    vq=flint.fmpq_mat(d,1,[Q(int(round(t*1000)),1000) for t in v])
    rq=(vq.transpose()*S*vq)[0,0]/(vq.transpose()*vq)[0,0]/math.perm(n,m)
    print(n,m,d,r,"den",den,"exact Rayleigh/perm",int(rq.p)/int(rq.q),"lcm den of U:", max(int(Uq[i,j].q) for i in range(d) for j in range(R)).bit_length(),"bits")
    return Uq,vq,rq
if __name__=="__main__":
    n,m,d,r,den=map(int,sys.argv[1:6]); run(n,m,d,r,den)

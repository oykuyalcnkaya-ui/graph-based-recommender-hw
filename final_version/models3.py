"""Final-version evaluation: artwork = user, context card = item. Same held-out artworks as the project (split_fixed.csv)."""
import sys,pickle,itertools,json
for p in ('final','ablation','clickstream'): sys.path.insert(0,p)
import numpy as np,pandas as pd,torch
torch.set_num_threads(4)
L=pickle.load(open('lab.pkl','rb')); arts,ctx,gain,elig,own,clicks=[L[k] for k in('arts','ctx','gain','elig','own','clicks')]
ai={a:i for i,a in enumerate(arts)}; TU=np.array([ai[a] for a in L['tune']]); TE=np.array([ai[a] for a in L['test']])
r=np.random.default_rng(2026); q=r.permutation(TU); VA,TR=np.sort(q[:len(q)//5]),np.sort(q[len(q)//5:])
gn=gain/np.maximum(gain.max(1,keepdims=True),1e-9)     # gain relative to the artwork's best card
df=L['df']; cix={c:j for j,c in enumerate(ctx)}; nI=len(ctx); nU=len(arts)
disc=1/np.log2(np.arange(2,12))
def order(S,U,own_first):
    s=S[U].astype(float).copy(); s=s+np.random.default_rng(0).random(s.shape)*1e-9
    if own_first: s=(s-s.min(1,keepdims=True))/(np.ptp(s,1)[:,None]+1e-12)+10*own[U]
    s[~elig[U]]=-1e9
    return np.argsort(-s,1)[:,:10]
def per(T,U,lab=gain):
    g=np.take_along_axis(lab[U],T,1); ideal=-np.sort(-lab[U],1)[:,:10]; h=g>0
    f=np.where(h.any(1),1/(h.argmax(1)+1),0)
    return dict(recall=h.sum(1)/(lab[U]>0).sum(1),ndcg=(g*disc).sum(1)/(ideal*disc).sum(1),mrr=f)
def Xof(U,al):      # known card lists of all artworks, plus reader clicks of the training artworks only
    X=own.astype(float).copy(); X[U]+=al*gn[U]; return X
def pop(U,months=slice(None)): 
    if months==slice(None): return np.tile(gn[U].sum(0),(nU,1))
    c=np.log2(1+clicks[months][:,U].sum(0)); c=c/np.maximum(c.max(1,keepdims=True),1e-9); return np.tile(c.sum(0),(nU,1))
def ease(X,lam,Q=own):
    G=X.T@X; P=np.linalg.inv(G+lam*np.eye(nI)); B=-P/np.diag(P); np.fill_diagonal(B,0); return Q@B
def knn(X,k,sh,Q=own):
    n=np.sqrt((X**2).sum(0)); S=(X.T@X)/(np.outer(n,n)+sh+1e-9); np.fill_diagonal(S,0)
    if k<nI: S=np.where(S>=-np.sort(-S,0)[k-1],S,0)
    return Q@S
def ials(X,d,reg,a,it=10):
    g=np.random.default_rng(2026); V=g.normal(0,.1,(nI,d)); R=(X>0)*1.0
    def half(F,X,R):
        G=F.T@F; E=np.einsum('nd,ne->nde',F,F).reshape(len(F),-1); A=(a*X)@E
        return np.linalg.solve(G+A.reshape(-1,d,d)+reg*np.eye(d),((R*(1+a*X))@F)[:,:,None])[:,:,0]
    for _ in range(it): U=half(V,X,R); V=half(U,X.T,R.T)
    return U@V.T
def rp3(X,al,be,Q=own):
    A=(X/np.maximum(X.sum(1,keepdims=True),1e-9))**al; Bt=(X.T/np.maximum(X.sum(0)[:,None],1e-9))**al
    W=(Bt@A)/np.maximum(X.sum(0),1e-9)**be; np.fill_diagonal(W,0); return Q@W
def lgcn(X,layers,d=64,lr=.01,l2=1e-4,ep=60,seed=2026,parts=False):
    torch.manual_seed(seed); M=torch.tensor(X,dtype=torch.float32); D=1/M.sum(1).clamp(min=1e-9).sqrt(); K=1/M.sum(0).clamp(min=1e-9).sqrt(); N=D[:,None]*M*K
    U=torch.nn.Parameter(torch.randn(nU,d)*.1); V=torch.nn.Parameter(torch.randn(nI,d)*.1); o=torch.optim.Adam([U,V],lr)
    u,i=np.nonzero(X); w=X[u,i]; pr=w/w.sum(); g=np.random.default_rng(seed)
    def enc():
        a,b=U,V; sa,sb=a,b
        for _ in range(layers): a,b=N@b,N.T@a; sa=sa+a; sb=sb+b
        return sa/(layers+1),sb/(layers+1)
    for _ in range(ep*3):
        k=g.choice(len(u),4096,p=pr); j=g.integers(0,nI,4096); a,b=enc()
        uu=torch.tensor(u[k]); ii=torch.tensor(i[k]); jj=torch.tensor(j)
        x=(a[uu]*b[ii]).sum(1)-(a[uu]*b[jj]).sum(1)
        l=-torch.nn.functional.logsigmoid(x).mean()+l2*(U[uu].pow(2).sum()+V[ii].pow(2).sum()+V[jj].pow(2).sum())/4096
        o.zero_grad(); l.backward(); o.step()
    with torch.no_grad(): a,b=enc(); return (a@b.T).numpy()
FIT=dict(
 MostPopular=(lambda U:pop(U),[{}]),
 RecentPopular=(lambda U,m:pop(U,slice(12-m,12)),[dict(m=m) for m in(1,2,3,6)]),
 ItemKNN=(lambda U,al,k,sh:knn(Xof(U,al),k,sh),[dict(al=a,k=k,sh=s) for a in(0,3,10) for k in(20,100,nI) for s in(0,10)]),
 EASE=(lambda U,al,lam:ease(Xof(U,al),lam),[dict(al=a,lam=l) for a in(0,1,3,10,30) for l in(1,10,100,1000)]),
 iALS=(lambda U,al,d,reg,a:ials(Xof(U,al),d,reg,a),[dict(al=x,d=d,reg=r,a=a) for x in(0,3,10) for d in(16,48) for r in(1,10) for a in(1,10)]),
 RP3beta=(lambda U,al,alpha,be:rp3(Xof(U,al),alpha,be),[dict(al=a,alpha=p,be=b) for a in(0,3,10) for p in(.6,1,1.5) for b in(0,.3,.6)]),
 LightGCN=(lambda U,al,layers:lgcn(Xof(U,al),layers),[dict(al=a,layers=l) for a in(0,3,10) for l in(1,2,3)]))

import sys,pickle,json,itertools
import numpy as np,pandas as pd,torch
import models3 as m3
from models3 import own,arts,ctx,ai,cix,nI,ials,df,lgcn
users,log=pickle.load(open('su/sim.pkl','rb')); nS=len(users); nA=len(arts); A=log.art.map(ai).to_numpy(); C=log.card.map(cix).to_numpy(); U=log.user.to_numpy(); ST=log.step.to_numpy()
disc=1/np.log2(np.arange(2,12))
def req(steps):      # one request per user and step: (user, artwork) -> clicked cards
    R=np.zeros((nS*len(steps),nI),bool); k=np.isin(ST,steps); R[U[k]*len(steps)+ST[k]-min(steps),C[k]]=True
    return np.repeat(np.arange(nS),len(steps)),np.array([ai[u['seq'][s]] for u in users for s in steps]),R
VAL,TST=req([12,13]),req([14,15])
def mats(T):         # what is known before step T: user clicks, clicks per artwork, the artworks' own cards
    k=ST<T; H=np.zeros((nS,nI)); np.add.at(H,(U[k],C[k]),1); H=np.minimum(H,1)
    G=np.zeros((nA,nI)); np.add.at(G,(A[k],C[k]),1); G=G/np.maximum(G.max(1,keepdims=True),1); return H,G
def top(S,q,of):
    s=S+np.random.default_rng(0).random(S.shape)*1e-9
    if of: s=(s-s.min(1,keepdims=True))/(np.ptp(s,1)[:,None]+1e-12)+10*own[q[1]]
    return np.argsort(-s,1)[:,:10]
def met(T,q):
    h=np.take_along_axis(q[2],T,1); n=q[2].sum(1); idc=np.cumsum(disc)[np.minimum(n,10)-1]; k=len(T)//nS
    f=lambda x:x.reshape(nS,k).mean(1)
    return dict(recall=f(h.sum(1)/n),ndcg=f((h*disc).sum(1)/idc),mrr=f(np.where(h.any(1),1/(h.argmax(1)+1),0)))
def nodes(T,al): H,G=mats(T); return np.vstack([H,own+al*G])
def lin(fit):        # item-item models: visitor history + the artwork on screen (weight w)
    def f(T,q,al,w,**p):
        X=nodes(T,al); B=fit(X,**p); return X[q[0]]@B+w*X[nS+q[1]]@B
    return f
def B_ease(X,lam): return m3.ease(X,lam,Q=np.eye(nI))
def B_knn(X,k,sh): return m3.knn(X,k,sh,Q=np.eye(nI))
def B_rp3(X,alpha,be): return m3.rp3(X,alpha,be,Q=np.eye(nI))
def f_ials(T,q,al,w,**p): S=ials(nodes(T,al),**p); return S[q[0]]+w*S[nS+q[1]]
def f_lgcn(T,q,al,w,layers,seed=2026):
    m3.nU=nS+nA; S=lgcn(nodes(T,al),layers,seed=seed); return S[q[0]]+w*S[nS+q[1]]
def f_pop(T,q,m=99): k=(ST<T)&(ST>=T-m); return np.tile(np.bincount(C[k],minlength=nI).astype(float),(len(q[0]),1))
W=(1,3,10)
G=dict(MostPopular=(f_pop,[{}]),RecentPopular=(f_pop,[dict(m=m) for m in(1,2,4,8)]),
 ItemKNN=(lin(B_knn),[dict(al=a,w=w,k=k,sh=s) for a in(1,10) for w in W for k in(20,100,nI) for s in(10,100)]),
 EASE=(lin(B_ease),[dict(al=a,w=w,lam=l) for a in(1,10) for w in W for l in(1,10,100,500)]),
 RP3beta=(lin(B_rp3),[dict(al=a,w=w,alpha=p,be=b) for a in(1,10) for w in W for p in(1,1.5) for b in(.3,.6,.9)]),
 iALS=(f_ials,[dict(al=x,w=w,d=d,reg=10,a=a) for x in(1,10) for w in W for d in(32,96) for a in(1,10)]),
 LightGCN=(f_lgcn,[dict(al=x,w=w,layers=l) for x in(1,10) for w in(1,10) for l in(1,2,3)]))
if __name__=='__main__':
    o=[]
    for m in sys.argv[1:]:
        for p in G[m][1]:
            S=G[m][0](12,VAL,**p)
            for of in(0,1): o.append(dict(model=m,params=json.dumps(p),own_first=of,val=met(top(S,VAL,of),VAL)['ndcg'].mean()))
        x=pd.DataFrame(o); x=x[x.model==m].sort_values('val'); print(x.tail(2).to_string(),flush=True)
    pd.DataFrame(o).to_csv(f'su/tune_{sys.argv[1]}.csv',index=False)

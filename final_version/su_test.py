import glob
from su_base import *
t=pd.concat([pd.read_csv(f) for f in glob.glob('su/tune_*.csv')]); R={}
for m,g in t.groupby('model'):
    b=g.sort_values('val').iloc[-1]; p=json.loads(b.params); S=G[m][0](14,TST,**p); R[m]=met(top(S,TST,b.own_first),TST)
for n,f in(('Final model','full'),('No feedback','nofb'),('No motifs','nomotif'),('No type taste','notype'),('No depth learning','nodepth'),('Best possible','oracle')): R[n]=met(top(np.load(f'su/S_{f}.npy'),TST,0),TST)
print(pd.DataFrame({m:{k:v.mean() for k,v in r.items()} for m,r in R.items()}).T.round(4)); pd.DataFrame({m:r['ndcg'] for m,r in R.items()}).to_csv('su/ndcg_per_user.csv',index=False)
g=np.random.default_rng(1); f=R['Final model']['ndcg']
for b in('EASE','RP3beta','No feedback','No motifs','No type taste','No depth learning'):
    d=f-R[b]['ndcg']; B=d[g.integers(0,nS,(3000,nS))].mean(1); print(b,round(d.mean(),4),np.percentile(B,[2.5,97.5]).round(4),'p',np.mean([abs((d*g.choice([-1,1],nS)).mean())>=abs(d.mean()) for _ in range(3000)]))

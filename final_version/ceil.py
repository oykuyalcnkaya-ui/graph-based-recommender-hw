from models3 import *
from main3 import main_scores,v2
b=FIT['RP3beta'][0](TU,al=10,alpha=1.5,be=.6); f=(b-b.min(1,keepdims=True))/(np.ptp(b,1)[:,None]+1e-12)*.5
P=lambda S,lab=gain:{k:round(float(v.mean()),3) for k,v in per(order(S,TE,0),TE,lab).items()}
M=main_scores(v2.FINAL_V2)+f
print('main',P(M)); print('perfect order of own cards',P(np.where(own,gain*1e3+1,0)+f)); 
rs=[per(order(np.random.default_rng(s).random((nU,nI)),TE,1),TE)['ndcg'].mean() for s in range(20)]; print('random own order',np.mean(rs)); rs=[per(order(np.random.default_rng(s).random((nU,nI)),TE,0),TE)['ndcg'].mean() for s in range(5)];print('random catalogue',np.mean(rs))
T=order(M,TE,0); pp=per(T,TE); print('ndcg quantiles',np.percentile(pp['ndcg'],[10,25,50,75,90]).round(3)); r=(gain[TE]>0).sum(1); print('relevant per artwork',r.mean(),np.median(r),'precision',np.mean((np.take_along_axis(gain[TE],T,1)>0).sum(1)/10))
nomiss=np.array([((gain[u]>0)&~own[u]).sum()==0 for u in TE]); print('ndcg none missing/some',pp['ndcg'][nomiss].mean(),pp['ndcg'][~nomiss].mean(),nomiss.sum())
print('top card relevant',(np.take_along_axis(gain[TE],T,1)[:,0]>0).mean())
for q in ['The Birth of Venus','Pallas Athena','Olympia','The Night Watch']:
    d=df[df.artwork_label==q]; print(q,d.artwork_qid.unique(),d[['context_label','relation_type','relation_code']].values.tolist()[:25])

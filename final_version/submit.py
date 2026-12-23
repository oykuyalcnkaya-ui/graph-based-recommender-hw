"""Final file: the final model with the two-card cap, ten cards for each of the 1,112 artworks."""
from main3 import *
sys.path.insert(0,'/tmp/hw2/repo'); from rec import track
b=FIT['RP3beta'][0](TU,al=10,alpha=1.5,be=.6); f=(b-b.min(1,keepdims=True))/(np.ptp(b,1)[:,None]+1e-12)*.5
s=main_scores(v2.FINAL_V2)+f; t=df.drop_duplicates('context_qid').set_index('context_qid').relation_type; tid,_=pd.factorize(pd.Series([t[c] for c in ctx])); R=[]
for u in range(nU):
    k=np.zeros(9,int); n=0
    for j in np.argsort(-s[u]):
        if k[tid[j]]<2: k[tid[j]]+=1; n+=1; R.append((arts[u],n,ctx[j],round(s[u,j],4),bool(own[u,j])))
        if n==10: break
x=pd.DataFrame(R,columns=['user_id','rank','item_id','score','own']); g=x.groupby('user_id').item_id.nunique(); assert (g==10).all() and len(g)==1112
print('own share',x.own.mean(),'lists fully own',x.groupby('user_id').own.all().mean()); x.drop(columns='own').to_csv('submission.csv',index=False)
track.init('sqlite:////tmp/v3/mlflow_final.db','onepager_final_version')
with track.run('submission_two_card_cap') as i: track.log(dict(users_ok=1112))
e=json.load(open('extras.json')); e['run_submission']=i[:6]; json.dump(e,open('extras.json','w'),indent=1); print(i[:6])

from simcmp import *
import itertools
cards=pd.read_csv(CARDS,encoding='utf-8-sig'); people,R=sa.read_responses(RESP,cards); c=cards.set_index('card_code').loc[R.columns]
dv=cs.view_frame(d,'COMBINED'); ml=d['clicks_ml']; key={(a,b):i for i,(a,b) in enumerate(zip(df.artwork_qid,df.context_qid))}
ix=[key.get((a,b)) for a,b in zip(c.artwork_qid,c.context_qid)]
t=pd.DataFrame(dict(art=c.artwork_qid.values,title=df.artwork_label[ix].values,card=df.context_label[ix].values,type=c.relation_type.values,layer=c.layer.values,rating=R.mean().values,var=R.var().values,useful=(R>=4).mean().values,clicks=ml[ix].values,gain=dv.gain[ix].values.astype(float),cand=dv.clicks[ix].notna().values))
print(t.drop(columns=['art','gain']).round(2).to_string())
def pairs(r,g):
    a=n=0
    for i,j in itertools.combinations(range(len(r)),2):
        if g[i]!=g[j] and r[i]!=r[j]: n+=1; a+=(r[i]>r[j])==(g[i]>g[j])
    return a,n
t=t[t.cand]; rs=[];P=[0,0];top=0;used=0
for k,g in t.groupby('art'):
    if g.gain.nunique()<2: print('no variation',g.title.iloc[0]); continue
    used+=1; rs.append(g.rating.rank().corr(g.gain.rank())); a=pairs(g.rating.values,g.gain.values); P[0]+=a[0];P[1]+=a[1]; top+=g.rating.idxmax() in g.index[g.gain==g.gain.max()]; print(g.title.iloc[0],len(g),round(rs[-1],2),a)
obs=np.mean(rs); rng=np.random.default_rng(0); G=[g for _,g in t.groupby('art') if g.gain.nunique()>1]
null=[np.mean([pd.Series(rng.permutation(g.rating.values)).rank().corr(g.gain.rank().reset_index(drop=True)) for g in G]) for _ in range(3000)]
print('mean spearman',obs,'p two-sided',np.mean(np.abs(null)>=abs(obs)),'pairs',P,P[0]/P[1],'top',top,used)
z=lambda x:(x-x.mean())
t['rz']=t.groupby('art').rating.transform(z); t['gz']=t.groupby('art').gain.transform(lambda x:x/max(x.max(),1e-9)); t['gz']=t.groupby('art').gz.transform(z)
print('pooled pearson within artwork',t.rz.corr(t.gz)); print(t.groupby('type')[['rating','gain','clicks']].mean().round(2),t.groupby('layer')[['rating','gain','clicks']].mean().round(2)); q=t.groupby('type')[['rz','gz']].mean(); print('type-level spearman',q.rz.corr(q.gz,method='spearman'),len(q))
ty=t.groupby('type').clicks.sum(); print((ty/ty.sum()).round(3)); s=t.rating; print('rating range',s.min(),s.max(),'cv',s.std()/s.mean(),'clicks cv',t.clicks.std()/t.clicks.mean())

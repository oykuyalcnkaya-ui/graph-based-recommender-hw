"""Test scores, ablations, graph, forensics, business rule and submission on the final project version."""
from models3 import *
import glob, shutil, hashlib
from main3 import main_scores, ix, ab, v2
sys.path.insert(0,'/tmp/hw2/repo')
from rec import track; from rec.graph import describe; import scipy.sparse as sp
from scipy.stats import wilcoxon
track.init('sqlite:////tmp/v3/mlflow_final.db','onepager_final_version')
TQ=pd.concat([pd.read_csv(f) for f in glob.glob('tune_*.csv')]); TQ.to_csv('tuning.csv',index=False)
best={m:(json.loads(b.params),int(b.own_first),b.val) for m,g in TQ.groupby('model') for b in [g.sort_values('val',ascending=False).iloc[0]]}
print(best)
TT=df.drop_duplicates('context_qid').set_index('context_qid').relation_type; tid,tn=pd.factorize(pd.Series([TT[c] for c in ctx])); 
rngb=np.random.default_rng(2026).integers(0,len(TE),(5000,len(TE)))
bt=lambda x:(x.mean(),*np.percentile(x[rngb].mean(1),[2.5,97.5]))
def perm(d): s=np.random.default_rng(2026).choice([-1,1],(10000,len(d))); return ((np.abs((s*d).mean(1))>=abs(d.mean())-1e-15).sum()+1)/10001
def ent(T): return np.array([-(p*np.log2(p)).sum() for r in T for p in [np.unique(tid[r],return_counts=True)[1]/len(r)]])
R={};ROW=[]
def rec(name,Ts,params={}):
    Ts=Ts if isinstance(Ts,list) else [Ts]
    P={k:np.mean([per(T,TE)[k] for T in Ts],0) for k in('recall','ndcg','mrr')}; b=bt(P['ndcg'])
    own10=per(Ts[0],TE,gain*own)
    r=dict(model=name,recall=P['recall'].mean(),ndcg=b[0],ndcg_lo=b[1],ndcg_hi=b[2],mrr=P['mrr'].mean(),coverage=np.mean([len(np.unique(T))/nI for T in Ts]),diversity=np.mean([ent(T).mean() for T in Ts]),ndcg_own_labels=own10['ndcg'].mean())
    with track.run(name,params) as i: track.log({k:v for k,v in r.items() if k!='model'})
    r['run']=i[:6]; R[name]=P['ndcg'];ROW.append(r); return r
S={}
for m in FIT:
    p,of,_=best[m]
    if m=='LightGCN': Ts=[order(lgcn(Xof(TU,p['al']),p['layers'],seed=s),TE,of) for s in(2026,2027,2028)]; rec(m,Ts,p); continue
    S[m]=FIT[m][0](TU,**p); rec(m,order(S[m],TE,of),dict(p,own_first=of))
fill=S['RP3beta']; fill01=(fill-fill.min(1,keepdims=True))/(np.ptp(fill,1)[:,None]+1e-12)*.5   # gap-fill when an artwork has fewer than ten cards
def MT(cfg,U=TE,u=1.0): return order(main_scores(cfg,u)+fill01,U,0)
F=v2.FINAL_V2; M0=MT(F); rec('Main',M0,F)
ABL={'without click type prior':dict(F,type_pow=0),'without text similarity':dict(F,a_text=0.0),'without PPR':dict(F,a_text=1.0),'without MMR':dict(F,gamma_div=0.0,max_per_type=99),'without gap-fill':None}
for n,c in ABL.items(): rec(n,MT(c) if c else order(main_scores(F),TE,1),c or {})
ty=v2.TYPE_W; tyS=np.array([ty[tn[i]] for i in tid])[None]+1e-3*fill01; rec('Card type rule',order(np.broadcast_to(tyS,(nU,nI)),TE,1))
cmp=[]
def test(a,b): d=R[a]-R[b]; m=bt(d); cmp.append(dict(a=a,b=b,diff=m[0],lo=m[1],hi=m[2],p=perm(d)))
for b in list(FIT)+['Card type rule']: test('Main',b)
for n in ABL: test('Main',n)
c=pd.DataFrame(cmp); sub=c.b.str.startswith('without'); q=c[sub].sort_values('p'); h=np.maximum.accumulate(q.p*np.arange(len(q),0,-1)).clip(upper=1); c.loc[h.index,'holm']=h
res=pd.DataFrame(ROW); print(res.round(4).to_string()); print(c.round(4).to_string()); 
X={}
# stage 1
rel=gain[TE]>0; X['stage1']=dict(recall_kg=float(((rel&own[TE]).sum(1)/rel.sum(1)).mean()),mean_cards=float((own&elig)[TE].sum(1).mean()),short=float(((own&elig)[TE].sum(1)<10).mean()),recall_rp3_top200=float(np.mean([ (gain[u][t]>0).sum()/(gain[u]>0).sum() for u,t in zip(TE,np.argsort(-np.where(elig[TE],fill[TE]+10*own[TE],-1e9),1)[:,:200])])))
# graph
g=describe(sp.csr_matrix(own.astype(float)),tid); print(str(g)[:1800])
lay={l:np.mean([per(order(lgcn(Xof(TU,best['LightGCN'][0]['al']),l,seed=s),TE,best['LightGCN'][1]),TE)['ndcg'].mean() for s in(2026,2027)]) for l in(1,2,3,4,6)}; X['layers']=lay
nown=own[TE].sum(1); grp=np.digitize(nown,np.percentile(nown,[33.3,66.7]),right=True)
X['groups']={int(k):dict(n=int((grp==k).sum()),cards=[int(nown[grp==k].min()),int(nown[grp==k].max())],**{m:float(R[m][grp==k].mean()) for m in('Main','RP3beta','LightGCN','EASE','ItemKNN','Card type rule')}) for k in range(3)}
hc=np.array([L['hasc'][i] for i in TE]); X['label']={k:{m:float(R[m][x].mean()) for m in('Main','RP3beta')}|{'n':int(x.sum())} for k,x in(('clicks',hc),('links',~hc))}
rm=pd.read_csv('/mnt/project-files/influence_cards/results/removed_cards.csv'); X['removed']=dict(n=len(rm),types=rm.relation_type.value_counts().to_dict())
rm=rm[rm.context_qid.isin(cix)&rm.artwork_qid.isin(ai)]; bad=own.copy(); bad[rm.artwork_qid.map(ai),rm.context_qid.map(cix)]=True; X['removed']['in_catalogue']=len(rm)
_own=own; import models3
def withbad(m):
    models3.own=bad; p,of,_=best[m]; Xb=Xof(TU,p['al'])
    Sx=rp3(Xb,p['alpha'],p['be'],Q=bad) if m=='RP3beta' else lgcn(Xb,p['layers'])
    T=order(Sx,TE,of); models3.own=_own; return per(T,TE)['ndcg']
X['with_false_cards']={m:[float(withbad(m).mean()),float(R[m].mean())] for m in('RP3beta','LightGCN')}
o=pd.read_csv('final/results_v2/clickstream_v2_per_artwork.csv');n=pd.read_csv('final/results_fixed_graph/v2/clickstream_v2_per_artwork.csv')
f=lambda t:t[(t['view']=='COMBINED')&(t.variant=='Final model')].set_index('artwork_qid').ndcg5
z=pd.concat([f(o),f(n)],axis=1,join='inner').loc[lambda x:x.index.isin(L['test'])]; X['main_before_after_ndcg5']=[len(z),*z.mean().tolist()]
# errors by card group
it=own.sum(0); tb=M0; hitm=np.zeros((len(TE),nI),bool); np.put_along_axis(hitm,tb,True,1); r0=gain[TE]>0
ty_err={t:[int(r0[:,tid==i].sum()),float(hitm[:,tid==i][r0[:,tid==i]].mean())] for i,t in enumerate(tn)}; X['hit_by_type']=ty_err
X['hit_own_vs_other']=[float(hitm[r0&own[TE]].mean()),float(hitm[r0&~own[TE]].mean()),int((r0&~own[TE]).sum()),int(r0.sum())]
# business rule: hard cap per card type
def cap(U,c):
    s=main_scores(F)+fill01; s[~elig]=-1e9; out=[]
    for u in U:
        k=np.zeros(len(tn),int); l=[]
        for j in np.argsort(-s[u]):
            if k[tid[j]]<c: l.append(j); k[tid[j]]+=1
            if len(l)==10: break
        out.append(l)
    return np.array(out)
base={0:per(MT(F,VA),VA)['ndcg'],1:R['Main']}; sw=[]
mx=lambda T:np.array([np.bincount(tid[r]).max() for r in T])
print('largest type count main',np.bincount(mx(M0)))
for c_ in range(9,1,-1):
    for s,U in((0,VA),(1,TE)):
        T=cap(U,c_); a=per(T,U)['ndcg']; b=a-base[s]; bb=b[np.random.default_rng(1).integers(0,len(b),(3000,len(b)))].mean(1)
        sw.append(dict(cap=c_,split='VT'[s],ndcg=a.mean(),d=b.mean(),lo=np.percentile(bb,2.5),hi=np.percentile(bb,97.5),entropy=ent(T).mean(),ok=(mx(T)<=c_).mean()))
sw=pd.DataFrame(sw); print(sw.round(4).to_string()); v=sw[sw.split=='V']; ch=int(v[-v.lo<=.05*base[0].mean()].cap.min()); X['cap']=ch; X['main_ok_at_cap']=float((mx(M0)<=ch).mean())
rec('Constrained',cap(TE,ch),dict(cap=ch)); test('Constrained','Main')
res=pd.DataFrame(ROW); c2=pd.DataFrame(cmp); c2['holm']=c.holm; 
al=np.arange(nU); s=main_scores(F)+fill01; T=order(s,al,0); sub=pd.DataFrame(dict(user_id=np.repeat(arts,10),rank=np.tile(range(1,11),nU),item_id=np.array(ctx)[T].ravel(),score=np.take_along_axis(s,T,1).ravel().round(4)))
okk=(np.take_along_axis(elig,T,1).all(1)); X['submission']=[int(okk.sum()),nU]; sub.to_csv('submission.csv',index=False)
for k,m in dict(data=dict(users=nU,items=nI,interactions=len(df),train=len(TR),valid=len(VA),test=len(TE)),graph={f'layers_{a}':b for a,b in lay.items()},forensics=dict(removed=X['removed']['n']),submission=dict(users_ok=int(okk.sum())),tuning={a:b[2] for a,b in best.items()}).items():
    with track.run(k,{'cards_sha256':hashlib.sha256(open('cards.csv','rb').read()).hexdigest()}) as i: track.log(m)
    X['run_'+k]=i[:6]
res.to_csv('results.csv',index=False); c2.to_csv('tests.csv',index=False); sw.to_csv('constraint.csv',index=False)
pd.DataFrame(R,index=L['test']).to_csv('ndcg_per_artwork.csv'); json.dump(X,open('extras.json','w'),indent=1,default=float); print(json.dumps(X,indent=0,default=float)); print(res.tail(1).round(4).to_string(),c2.tail(1).round(4).to_string())

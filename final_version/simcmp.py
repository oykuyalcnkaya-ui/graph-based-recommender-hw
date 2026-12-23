"""Are the simulated users distributed like the 88 survey respondents? One row per column."""
import sys,pickle,os
for p in('final','ablation','clickstream','feedback'): sys.path.insert(0,p)
import numpy as np,pandas as pd
from scipy.stats import levene,ks_2samp
import final_model as fm1,final_model_v2 as v2
fm1.FINAL=v2.FINAL_V2; fm1.final_prior=v2.final_prior_v2
import final_simulation as sim, clickstream_ablation as cs, ablation_study as ab, survey_ablation as sa
sim.final_prior=v2.final_prior_v2
df=ab.load_cards('cards.csv')
if not os.path.exists('d.pkl'): cs.build_labels(df,'clickstream/prep').to_pickle('d.pkl')
d=pd.read_pickle('d.pkl'); 
RESP,CARDS='survey/six/responses_clean.csv','survey/six/survey_cards_30_tr_v2.csv'
prof=sim.respondent_profiles(RESP,CARDS,df); model=sim.build_model(df,v2.FINAL_V2); info=sim.clickstream_appeal(df,d); users=sim.make_users(model,prof,info)
T=list(model.types); have=set(pd.read_csv(CARDS,encoding='utf-8-sig').relation_type)
def frame(P,real):
    r=[]
    for p in P:
        t=p['taste'] if not real else np.array([p['taste'].get(x,0) for x in T]); a=p['answers']
        r.append({'S1 familiarity':a[0],'S2 quiz':a[1],'S3 depth wanted':a[2],'start level u0':fm1.start_level(a),'preferred level u*':p['u_star'],**{f'taste level {i+1}':p['layer_c'][i] for i in range(3)},**{f'taste {x}':v for x,v in zip(T,t) if x in have}})
    return pd.DataFrame(r)
def compare(A,B):
    o=[]
    for c in A:
        a,b=A[c],B[c]; o.append(dict(column=c,mean_survey=a.mean(),mean_sim=b.mean(),var_survey=a.var(),var_sim=b.var(),ratio=b.var()/a.var() if a.var()>1e-12 else np.nan,levene_p=levene(a,b).pvalue if a.var()>1e-12 else np.nan,ks=ks_2samp(a,b).statistic,ks_p=ks_2samp(a,b).pvalue))
    return pd.DataFrame(o)
if __name__=='__main__':
    A,B=frame(prof,1),frame(users,0); t=compare(A,B); print(t.round(3).to_string()); t.to_csv('sim_vs_survey.csv',index=False)
    r=t.ratio.dropna(); print('var similarity mean min/max',np.minimum(r,1/r).mean(),'1-KS mean',(1-t.ks).mean()); ca,cb=A.corr().values,B.corr().values; iu=np.triu_indices(len(ca),1); m=~np.isnan(ca[iu]); print('corr of correlation matrices',np.corrcoef(ca[iu][m],cb[iu][m])[0,1])
    # unseen people: build from half of the respondents, compare with the other half
    rr=[]; ks=[];ref=[]
    for s in range(20):
        g=np.random.default_rng(s).permutation(88); h=[prof[i] for i in g[:44]]; o=frame([prof[i] for i in g[44:]],1); sim.N_USERS=600
        u=sim.make_users(model,h,info,seed=s); q=compare(o,frame(u,0)); rr.append(np.minimum(q.ratio,1/q.ratio).values); ks.append(q.ks.values)
        q=compare(o,frame(h,1)); ref.append(np.minimum(q.ratio,1/q.ratio).values)
    print('unseen half: var similarity',np.nanmean(rr),'1-KS',1-np.nanmean(ks),'; real half vs real half',np.nanmean(ref)); print(dict(zip(A,np.nanmean(rr,0).round(2))))
    # what users DO: simulated preference for the 30 survey cards vs real ratings
    cards=pd.read_csv(CARDS,encoding='utf-8-sig'); people,R=sa.read_responses(RESP,cards); cards=cards.set_index('card_code').loc[R.columns]
    key={(a,c):i for i,(a,c) in enumerate(zip(df.artwork_qid,df.context_qid))}; rows=[key.get((a,c)) for a,c in zip(cards.artwork_qid,cards.context_qid)]; ok=[i for i,x in enumerate(rows) if x is not None]; print('survey cards in data',len(ok))
    G=np.array([[sim.gain(model,np.array([rows[i]]),u,cards.artwork_qid.iloc[i],info[0])[0] for i in ok] for u in users]); X=R.to_numpy(float)[:,ok]; art=cards.artwork_qid.to_numpy()[ok]
    def within(M):
        M=M.copy()
        for a in np.unique(art): k=art==a; M[:,k]=M[:,k]-np.nanmean(M[:,k],1,keepdims=True)
        return M/np.nanstd(M,1,keepdims=True)
    x,g=within(X),within(np.log(G)); print('card means corr (within artwork, sim vs survey)',np.corrcoef(np.nanmean(x,0),g.mean(0))[0,1],'spearman',pd.Series(np.nanmean(x,0)).corr(pd.Series(g.mean(0)),method='spearman'))
    vr=g.var(0)/np.nanvar(x,0); print('per-card between-user variance ratio: median',np.median(vr),'range',vr.min(),vr.max(),'within 0.5-2:',((vr>.5)&(vr<2)).sum(),'mean min/max',np.minimum(vr,1/vr).mean())
    first=[np.mean([X[:,k][i].argmax()==0 for i in range(1)]) for k in [art==art[0]]]
    ty=cards.relation_type.to_numpy()[ok]; print(pd.DataFrame({'survey':pd.Series(np.nanmean(x,0)).groupby(ty).mean(),'sim':pd.Series(g.mean(0)).groupby(ty).mean()}).round(2))

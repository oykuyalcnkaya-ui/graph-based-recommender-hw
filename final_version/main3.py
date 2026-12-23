from models3 import *
import ablation_study as ab, final_model_v2 as v2
ix=ab.Index(df)
def main_scores(cfg,u=1.0,df_=None,ix_=None):
    D=df if df_ is None else df_; I=ix if ix_ is None else ix_
    pr=v2.final_prior_v2(D,cfg); S=np.zeros((nU,nI)); C=D.context_qid.map(cix).to_numpy()
    for a in I.arts:
        o=ab.recommend_all(I,a,pr,cfg,ab.lam_of(cfg,0),u); S[ai[a],C[o]]=len(o)-np.arange(len(o))
    return S
if __name__=='__main__':
    F=v2.FINAL_V2; S=main_scores(F)
    for n,U in(('val',VA),('test',TE)):
        T=order(S,U,1); a=per(T,U); b=per(T,U,gain*own)
        print(n,{k:round(v.mean(),4) for k,v in a.items()},'own-card labels',{k:round(v.mean(),4) for k,v in b.items()})
    out=(gain>0)&~own; j,c=np.nonzero(out[TE])
    t=df.drop_duplicates('context_qid').set_index('context_qid').relation_type
    print(pd.Series([t[ctx[x]] for x in c]).value_counts())
    lab=df.drop_duplicates('context_qid').set_index('context_qid').context_label; al=df.drop_duplicates('artwork_qid').set_index('artwork_qid').artwork_label
    for k in np.random.default_rng(1).choice(len(j),14,False): print(al[arts[TE[j[k]]]],'->',lab[ctx[c[k]]])
    n=own[TE].sum(1); print('own cards per artwork',n.mean(),np.percentile(n,[0,10,50,90,100])); print(pd.Series(own.sum(0)).describe())

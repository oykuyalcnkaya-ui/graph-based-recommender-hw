from main3 import *
b2=FIT['RP3beta'][0](TR,al=10,alpha=1.5,be=.6); f2=(b2-b2.min(1,keepdims=True))/(np.ptp(b2,1)[:,None]+1e-12)*.5
s=main_scores(v2.FINAL_V2)+f2; s[~elig]=-1e9; t=df.drop_duplicates('context_qid').set_index('context_qid').relation_type; tid,_=pd.factorize(pd.Series([t[c] for c in ctx]))
base=per(order(s,VA,0),VA)['ndcg']
for c in range(9,1,-1):
    o=[]
    for u in VA:
        k=np.zeros(9,int); l=[]
        for j in np.argsort(-s[u]):
            if k[tid[j]]<c: l.append(j);k[tid[j]]+=1
            if len(l)==10: break
        o.append(l)
    d=per(np.array(o),VA)['ndcg']-base; b=d[np.random.default_rng(1).integers(0,len(d),(3000,len(d)))].mean(1); print(c,round((base+d).mean(),4),round(d.mean(),4),np.percentile(b,2.5).round(4))

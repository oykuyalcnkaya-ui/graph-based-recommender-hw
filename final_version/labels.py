"""Relevance of EVERY catalogue card for every artwork, with the project's own label rule (cell P), plus the month."""
import sys, os, json, pickle
import numpy as np, pandas as pd
for p in ('final','ablation','clickstream'): sys.path.insert(0,p)
import ablation_study as ab, clickstream_ablation as cs, final_tune_confirm as ftc
P='clickstream/prep'
df=ab.load_cards('cards.csv'); ix=ab.Index(df)
d=cs.build_labels(df,P)
ftc.SURVEY_ARTS.update(pd.read_csv('survey/six/survey_cards_30_tr_v2.csv',encoding='utf-8-sig').artwork_qid.unique())
import baselines_eval as be, final_v2_build as fb
ev=fb.EvaluatorV2(df,ix,d); tune,test=ftc.split(ev)
arts=list(ix.arts); ctx=sorted(df.context_qid.unique()); ai={a:i for i,a in enumerate(arts)}
months=[f'2025-12']+[f'2026-{m:02d}' for m in range(1,12)]
clicks=np.zeros((12,len(arts),len(ctx)),np.float32); avail=np.zeros((len(arts),len(ctx)),bool)
tml=json.load(open(P+'/titles_ml.json')); en=json.load(open(P+'/enwiki_titles.json'))
first=d.drop_duplicates('artwork_qid').set_index('artwork_qid')
def add(lang,files,at,ct):
    av=np.array([a is not None for a in at])[:,None]&np.array([c is not None for c in ct])[None]
    avail[av]=True
    ta={a:i for i,a in enumerate(at) if a}; tc={}
    for j,c in enumerate(ct):
        if c: tc.setdefault(c,[]).append(j)
    x=pd.concat([pd.read_csv(f,sep='\t',header=None,quoting=3,names=['month','prev','curr','type','n']) for f in files])
    x=x[x.type.isin(['link','other'])&x.prev.isin(ta.keys())&x.curr.isin(tc.keys())]
    for m,p,c,n in x[['month','prev','curr','n']].itertuples(index=False):
        for j in tc[c]: clicks[months.index(str(m)[:7]),ta[p],j]+=n
D=P+'/clickstream_filtered/'
at=[first.art_title[a] if first.art_ok[a] else None for a in arts]; ct=[cs.norm_title(en[c]) if isinstance(en.get(c),str) else None for c in ctx]
add('en',[D+f for f in os.listdir(D)],at,ct); en_av=avail.copy()
D=P+'/clickstream_filtered_ml/'
for l in sorted({k.split('|')[0] for k in tml}):
    fs=[D+f for f in os.listdir(D) if f.startswith(l+'-')]
    if not fs: continue
    a=pd.Series([tml.get(f'{l}|{q}') for q in arts],dtype=object); a=a.where(~a.duplicated(keep=False))
    add(l,fs,[x if isinstance(x,str) else None for x in a],[tml.get(f'{l}|{q}') for q in ctx])
# English link positions over the whole catalogue (silver label for artworks nobody clicked from)
link=np.zeros(avail.shape,np.float32)
import glob
low={}
for j,c in enumerate(ct):
    if c: low.setdefault(c.lower(),[]).append(j)
for a in arts:
    t=at[ai[a]]; f=P+'/wikitext/'+str(t).replace('/','%2F')+'.txt'
    if t and os.path.exists(f):
        for k,v in cs.wikilinks(open(f,encoding='utf-8').read()).items():
            for j in low.get(k.lower(),[]): link[ai[a],j]=max(link[ai[a],j],1/np.log2(2+v))
dv,c=ev.views['COMBINED']
G=np.log2(1+clicks.sum(0)); cix={q:i for i,q in enumerate(ctx)}
own=np.zeros(avail.shape,bool); own[df.artwork_qid.map(ai),df.context_qid.map(cix)]=True
hasc=np.array([(G[i]*own[i]).max()>0 for i in range(len(arts))])
gain=np.where(hasc[:,None],G,link*en_av); elig=np.where(hasc[:,None],avail,en_av)
gain=gain*elig
g2=gain[df.artwork_qid.map(ai),df.context_qid.map(cix)]
keep=dv.clicks.notna().to_numpy()&df.artwork_qid.isin(c.keys()).to_numpy()
diff=np.abs(g2-dv.gain.to_numpy(float))[keep]; print('cards',keep.sum(),'max label gap',diff.max(),'n differ',(diff>1e-3).sum())
T=[ai[a] for a in sorted(test)]
pos=gain[T]>0
print('test arts',len(T),'tune',len(tune),'relevant per art, own / catalogue',(pos&own[T]).sum(1).mean(),pos.sum(1).mean(),'share of gain on own',(gain[T]*own[T]).sum()/gain[T].sum(), 'real clicks arts',hasc[T].sum())
print('clicks on pairs',clicks.sum(),'nonzero pair-months',(clicks>0).sum(),'pairs',(clicks.sum(0)>0).sum(), 'own pairs clicked',((clicks.sum(0)>0)&own).sum())
s=ev.per_artwork(dict(fb.v2.FINAL_V2,u=1.0),'COMBINED',test); print(s.mean(numeric_only=True))
pickle.dump(dict(arts=arts,ctx=ctx,gain=gain,elig=elig,own=own,clicks=clicks,tune=sorted(tune),test=sorted(test),hasc=hasc,df=df),open('lab.pkl','wb'))

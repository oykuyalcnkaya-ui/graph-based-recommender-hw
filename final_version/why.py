from models3 import *
import clickstream_ablation as cs,os
t=df.drop_duplicates('context_qid').set_index('context_qid'); al=df.drop_duplicates('artwork_qid').set_index('artwork_qid').artwork_label
en=json.load(open('clickstream/prep/enwiki_titles.json'))
rm=pd.read_csv('/mnt/project-files/influence_cards/results/removed_cards.csv'); rms=set(zip(rm.artwork_qid,rm.context_qid))
artist=df[df.relation_type=='Artist'].groupby('artwork_qid').context_qid.apply(set).to_dict()
e=pd.read_csv('/mnt/project-files/influence_cards/results/directed_edges.csv'); ec=list(e.columns)
ed=set(); 
q=[c for c in ec if e[c].astype(str).str.fullmatch(r'Q\d+').mean()>.9]; print(ec,q)
for a,b in e[q[:2]].itertuples(index=False): ed|={(a,b),(b,a)}
n=0;R=[]
hasc=L['hasc']; tc=clicks.sum(0)
for u in TE:
    a=arts[u]; f='clickstream/prep/wikitext/'+cs.norm_title(en.get(a) or 'zz__').replace('/','%2F')+'.txt'
    txt=open(f,encoding='utf-8').read() if os.path.exists(f) else ''
    lk={k.lower() for k in cs.wikilinks(txt)}
    for j in np.nonzero((gain[u]>0)&~own[u])[0]:
        c=ctx[j]; R.append(dict(a=a,al=al[a],c=c,card=t.context_label[c],type=t.relation_type[c],removed=(a,c) in rms,linked=cs.norm_title(en.get(c) or 'zz__').lower() in lk,
          stated=any((x,c) in ed for x in artist.get(a,set())|{a}),clicked=bool(hasc[u]),clicks=float(tc[u,j]),has_own_artist=a in artist, samelabel=t.context_label[c].lower() in al[a].lower()))
R=pd.DataFrame(R); print(len(R),R[['removed','linked','stated','clicked','samelabel']].sum()); print(R.type.value_counts()); print(pd.crosstab(R.type,[R.linked]))
print('artist cards: artwork without own artist card',(R[R.type=='Artist'].has_own_artist==False).sum(), 'lacking artist overall',sum(arts[u] not in artist for u in TE))
own_c=(tc*own)[TE].sum(); print('share of clicks outside',(tc*(~own))[TE].sum()/tc[TE].sum(), 'artworks affected',R.a.nunique())
no=[ (gain[u]>0)[~own[u]].sum() for u in TE]; print(np.bincount(no)[:12])
R.to_csv('why.csv',index=False)
for k,g in R.groupby('type'): print(k,'|', '; '.join(f'{x.al} -> {x.card} [{"R" if x.removed else ""}{"S" if x.stated else ""} {x.clicks:.0f}]' for x in g.sample(min(12,len(g)),random_state=2).itertuples()))
print(R.nlargest(12,'clicks')[['al','card','type','clicks','removed','stated']].to_string())

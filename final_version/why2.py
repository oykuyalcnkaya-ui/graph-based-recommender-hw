import pandas as pd
R=pd.read_csv('why.csv'); ov=lambda a,b:a.lower() in b.lower() or b.lower() in a.lower()
R['title']=[ov(c,a) for c,a in zip(R.card,R.al)]
df=pd.read_csv('cards.csv'); ns=df[df.relation_type=='MainSubject'].groupby('artwork_qid').size()
R['cause']='other'
R.loc[R.type.isin(['CulturalInfluence','Artist']),'cause']='no stated link person/work'
R.loc[(R.type=='MainSubject')&(R.a.map(ns).fillna(0)>=3),'cause']='subject limit 3'
R.loc[R.title,'cause']='title rule'
print(R.groupby(['cause','type']).agg(n=('a','size'),clicks=('clicks','sum'))); print(R.groupby('cause').agg(n=('a','size'),clicks=('clicks','sum')),R.clicks.sum())
print(R[R.title].nlargest(8,'clicks')[['al','card','type','clicks']])

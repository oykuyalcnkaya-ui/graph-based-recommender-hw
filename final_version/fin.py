from main3 import *
import time
sys.path.insert(0,'/tmp/hw2/repo'); from rec import track
F=v2.FINAL_V2; b=FIT['RP3beta'][0](TU,al=10,alpha=1.5,be=.6); f=(b-b.min(1,keepdims=True))/(np.ptp(b,1)[:,None]+1e-12)*.5
b2=FIT['RP3beta'][0](TR,al=10,alpha=1.5,be=.6); f2=(b2-b2.min(1,keepdims=True))/(np.ptp(b2,1)[:,None]+1e-12)*.5
val={p:per(order(main_scores(dict(F,type_pow=p))+f2,VA,0),VA)['ndcg'].mean() for p in(0,.5,1,2)}; print('val by type power',val)
t=time.time(); S=main_scores(F); print('ms per artwork',(time.time()-t)/nU*1000)
t=time.time(); FIT['RP3beta'][0](TU,al=10,alpha=1.5,be=.6); print('rp3 fit s',time.time()-t)
s=np.where(elig[TE],10*own[TE]+f[TE],-1e9); top=np.argsort(-s,1)[:,:200]; r200=np.mean([(gain[u][x]>0).sum()/(gain[u]>0).sum() for u,x in zip(TE,top)]); print('recall200',r200)
print('removed: artworks',pd.read_csv('/mnt/project-files/influence_cards/results/removed_cards.csv').artwork_qid.nunique())
sim=pd.read_csv('su/ndcg_per_user.csv').mean(); print(sim)
track.init('sqlite:////tmp/v3/mlflow_final.db','onepager_final_version')
with track.run('simulated_visitors') as i: track.log({k.replace(' ','_'):v for k,v in sim.items()})
with track.run('tuning_final') as j: track.log({**{f'main_val_type_pow_{k}':v for k,v in val.items()},**{f'baseline_val_{m}':g.val.max() for m,g in pd.read_csv('tuning.csv').groupby('model')}})
e=json.load(open('extras.json')); e.update(run_sim=i[:6],run_tuning=j[:6],val_pow={str(k):float(v) for k,v in val.items()},recall200=float(r200)); json.dump(e,open('extras.json','w'),indent=1)

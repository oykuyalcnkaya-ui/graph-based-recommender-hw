from models3 import *
from main3 import main_scores,v2
sys.path.insert(0,'/tmp/hw2/repo'); from rec import track
b=FIT['RP3beta'][0](TU,al=10,alpha=1.5,be=.6); s=main_scores(v2.FINAL_V2)+(b-b.min(1,keepdims=True))/(np.ptp(b,1)[:,None]+1e-12)*.5
T=np.argsort(-s,1)[:,:10]
x=pd.DataFrame(dict(user_id=np.repeat(arts,10),rank=np.tile(range(1,11),nU),item_id=np.array(ctx)[T].ravel(),score=np.take_along_axis(s,T,1).ravel().round(4)))
g=x.groupby('user_id').item_id.nunique(); assert (g==10).all() and len(g)==1112; x.to_csv('submission.csv',index=False)
track.init('sqlite:////tmp/v3/mlflow_final.db','onepager_final_version')
with track.run('submission') as i: track.log(dict(users_ok=1112))
e=json.load(open('extras.json')); e['submission']=[1112,1112]; e['run_submission']=i[:6]; json.dump(e,open('extras.json','w'),indent=1)

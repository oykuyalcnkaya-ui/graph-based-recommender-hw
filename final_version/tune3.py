from models3 import *
import time
out=[]
for m in sys.argv[1:]:
    f,g=FIT[m]; t=time.time()
    for p in g:
        S=f(TR,**p)
        for of in(0,1): out.append(dict(model=m,params=json.dumps(p),own_first=of,val=per(order(S,VA,of),VA)['ndcg'].mean()))
    x=pd.DataFrame(out); x=x[x.model==m]
    for of in(0,1): b=x[x.own_first==of].sort_values('val').iloc[-1]; print(m,of,b.params,round(b.val,4),flush=True)
    print(round(time.time()-t),'s',flush=True)
pd.DataFrame(out).to_csv(f'tune_{sys.argv[1]}.csv',index=False)

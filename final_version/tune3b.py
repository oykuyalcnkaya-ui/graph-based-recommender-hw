from models3 import *
out=[]
def go(m,g):
    f=FIT[m][0]
    for p in g:
        S=f(TR,**p)
        for of in(0,1): out.append(dict(model=m,params=json.dumps(p),own_first=of,val=per(order(S,VA,of),VA)['ndcg'].mean()))
    x=pd.DataFrame(out); print(x[x.model==m].sort_values('val').tail(4).to_string(),flush=True)
w=sys.argv[1]
if w=='a': go('RecentPopular',[dict(m=9)]); go('ItemKNN',[dict(al=a,k=k,sh=s) for a in(1,3,10,30) for k in(5,10,20,40) for s in(1,10,30,100)])
if w=='b': go('RP3beta',[dict(al=a,alpha=p,be=b) for a in(3,10,30,100) for p in(1,1.5,2,2.5) for b in(.3,.6,.9)])
if w=='c': go('EASE',[dict(al=a,lam=l) for a in(2,3,5) for l in(.1,.3,1,3)]); go('iALS',[dict(al=x,d=d,reg=r,a=a) for x in(10,30) for d in(48,96) for r in(1,10,30) for a in(1,3)])
if w=='d': go('LightGCN',[dict(al=a,layers=l) for a in(10,30,100) for l in(1,2,3)])
pd.DataFrame(out).to_csv(f'tune_x{w}.csv',index=False)

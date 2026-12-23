"""Final model with its feedback session, for every simulated visitor: python su_main.py <variant>"""
import sys
from su_base import *
from simcmp import sim,v2,fm1,df as D,info,model as M0
import feedback_motifs as fm
V={'full':({},{}),'nofb':({},{'feedback':False}),'nomotif':({},{'motifs':False}),'notype':({},{'type_taste':False}),'nodepth':({},{'eta_global':0.,'eta_local':0.}),'noclick':({'type_pow':0.},{}),'notext':({'a_text':0.},{}),'oracle':None}
CID=D.context_qid.map(cix).to_numpy(); ev={k:g for k,g in log.groupby(['user','step'])}
def scores(name,steps):
    S=np.zeros((nS*len(steps),nI))
    if name=='oracle':
        for u in users:
            for i,s in enumerate(steps): a=u['seq'][s]; r=M0.rows[a]; S[u['uid']*len(steps)+i,CID[r]]=1+sim.gain(M0,r,u,a,info[0])
        return S
    mc,sc=V[name]; cfg=dict(v2.FINAL_V2,**mc); m=sim.build_model(D,cfg); m.prior=v2.final_prior_v2(D,cfg)
    for u in users:
        s=m.session(u0=fm1.start_level(u['answers'],v2.FINAL_V2),cfg=dict(m.base_cfg,**sc))
        for n in range(max(steps)+1):
            a=u['seq'][n]
            if n in steps: o,_=s.rank(a); S[u['uid']*len(steps)+steps.index(n),CID[o]]=len(o)-np.arange(len(o))+1
            g=ev.get((u['uid'],n))
            if g is not None and n<max(steps):
                for r,e in zip(g.row,g.event): s.feedback(r,e)
            s._nodes_this_art.update(int(x) for x in m.node_id[m.rows[a]][:0]); s.next_artwork()
    return S
if __name__=='__main__':
    n=sys.argv[1]; steps=[14,15]; S=scores(n,steps); np.save(f'su/S_{n}.npy',S.astype(np.float32)); a=met(top(S,TST,0),TST); print(n,{k:round(v.mean(),4) for k,v in a.items()},flush=True)
    if n=='full': np.save('su/S_val.npy',scores(n,[12,13]).astype(np.float32)); np.save('su/S_next.npy',scores(n,[16]).astype(np.float32))

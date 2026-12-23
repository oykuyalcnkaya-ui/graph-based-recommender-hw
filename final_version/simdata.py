"""1,500 simulated visitors (noisy copies of the 88 survey respondents), 17 artworks each. Every card of an artwork is
visible, so the log does not favour our own ranking. Clicks follow final_simulation.py: 1 card, a 2nd with p = 0.5."""
import pickle
from simcmp import *
sim.N_USERS,sim.N_STEPS=1500,17
users=sim.make_users(model,prof,info); app=info[0]; log=[]
for u in users:
    r=np.random.default_rng(u['rs'])
    for n,a in enumerate(u['seq'][:16]):
        rows=model.rows[a]; g=sim.gain(model,rows,u,a,app); k=min(1+int(r.random()<.5),len(rows))
        for c in r.choice(len(rows),k,replace=False,p=g/g.sum()): log.append((u['uid'],n,a,rows[c],sim.event_for(model,rows[c],u,a,r)))
log=pd.DataFrame(log,columns=['user','step','art','row','event']); log['card']=df.context_qid.to_numpy()[log.row]
log[['user','step','art','card','event']].to_csv('su/interactions.csv',index=False)
pickle.dump((users,log),open('su/sim.pkl','wb')); print(len(log),log.user.nunique(),log.card.nunique(),log.art.nunique()); print(log.event.value_counts(normalize=True).round(3).to_dict())
sim.N_USERS=1500; t=compare(frame(prof,1),frame(users,0)); t.to_csv('su/sim_vs_survey.csv',index=False); r=t.ratio; print(t[['column','var_survey','var_sim','ratio','levene_p','ks_p']].round(3).to_string()); print(np.minimum(r,1/r).mean(),(1-t.ks).mean(),t.levene_p.min(),t.ks_p.min(),len(t))

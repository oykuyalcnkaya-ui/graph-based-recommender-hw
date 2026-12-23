"""Explains the final model's ten cards for one artwork: python explain_final.py --user Q45585"""
import argparse
from models3 import *
from main3 import main_scores, ix, ab, v2
a=argparse.ArgumentParser(); a.add_argument('--user',required=True); u=a.parse_args().user
F=v2.FINAL_V2; pr=v2.final_prior_v2(df,F); lam=ab.lam_of(F,0)
print(f"{df[df.artwork_qid==u].artwork_label.iloc[0]} ({u}). Score = {lam:.2f} x prior + {1-lam:.2f} x depth fit - {F['gamma_div']} per earlier card of the same type")
seen={}
for n,r in enumerate(ab.recommend_all(ix,u,pr,F,lam,1.0)[:10],1):
    c=df.loc[r]; dep=0 if c.generic_hub else np.exp(-(c.layer-1)**2/(2*F['sigma_l']**2)); k=seen.get(c.relation_type,0); seen[c.relation_type]=k+1
    print(f"{n:2d}. {c.context_label} [{c.relation_type}, level {c.layer}] {lam*pr[r]+(1-lam)*dep-F['gamma_div']*k:+.2f}: prior {pr[r]:.2f} (text {c.S_text_norm:.2f}, graph {c.S_PPR_norm:.2f}, click weight {v2.TYPE_W[c.relation_type]:.2f}), depth {dep:.2f}, repeats {k}")

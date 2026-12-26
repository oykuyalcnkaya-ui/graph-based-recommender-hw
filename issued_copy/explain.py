"""Why a user got these ten cards: python explain.py --user 100

A "user" is one ArtEmis comment. Uses the final model saved by `python onepager.py extras`.
"""
import argparse
import pickle

import numpy as np

import onepager as O

ap = argparse.ArgumentParser()
ap.add_argument("--user", type=int, required=True)
u = ap.parse_args().user
if not 0 <= u < O.NU:
    raise SystemExit(f"User ids run from 0 to {O.NU - 1}")


class _Load(pickle.Unpickler):
    def find_class(self, module, name):
        return getattr(O, name) if module == "__main__" else super().find_class(module, name)


m = _Load(open(O.OUT / "final_model.pkl", "rb")).load()
name = lambda i: f"{O.meta.context_label.iloc[i]} ({O.meta.relation_type.iloc[i]})"
who = O.prov.set_index("user").loc[u]
mine = O.inter.item[O.inter.user == u].values
print(f"User {u}: a comment on '{who.title}'\n  \"{str(who.utterance)[:160]}\"\nKnown cards ({len(mine)}): " + "; ".join(name(i) for i in mine))
cand, ok, z = m.signals(np.array([u]))
s = np.where(ok[0], sum(m.p["w"][k] * z[k][0] for k in O.SIGNALS), -np.inf)
B = m.parts["ease"].S
print("\nTop 10. Score = " + " + ".join(f"{m.p['w'][k]:.2f} x {k}" for k in O.SIGNALS))
for r, j in enumerate(np.argsort(-s, kind="stable")[:10], 1):
    i = cand[0][j]
    best = mine[np.argsort(-B[mine, i])[:2]]
    print(f"{r:2d}. {name(i):48s} {s[j]:6.2f}   " + "  ".join(f"{k} {m.p['w'][k] * z[k][0][j]:+.2f}" for k in O.SIGNALS)
          + "\n      strongest links: " + "; ".join(f"{O.meta.context_label.iloc[b]} ({B[b, i]:+.2f})" for b in best))

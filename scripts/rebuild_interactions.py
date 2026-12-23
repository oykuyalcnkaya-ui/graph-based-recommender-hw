"""Rebuilds prepared_interactions.csv exactly as exam.ipynb cell 2 does, from the two input files.

Artworks that cell 2 adds from Wikidata cannot matter: each has a title of its own, so its reviewers
get at most 3 cards and the 5-core filter removes them. Only the original card file is needed.
"""
import re
import sys

import numpy as np
import onnxruntime as ort
import pandas as pd
from tokenizers import Tokenizer

import recsys_project_toolkit as tk

KG, ART, MODEL, OUT = sys.argv[1:5]


def norm(s):
    s = re.sub(r"[^a-z0-9\s]", " ", str(s).lower())
    return re.sub(r"\s+", " ", s).strip()


tok = Tokenizer.from_file(f"{MODEL}/tokenizer.json")
tok.enable_truncation(256)
sess = ort.InferenceSession(f"{MODEL}/model.onnx", providers=["CPUExecutionProvider"])


def encode(texts, bs=128):
    """all-MiniLM-L6-v2: mean pooling, unit length. Sorted by length to save padding."""
    out = np.zeros((len(texts), 384), np.float32)
    enc = tok.encode_batch(list(texts))
    order = np.argsort([len(e.ids) if not e.attention_mask else sum(e.attention_mask) for e in enc])
    for s in range(0, len(order), bs):
        ix = order[s:s + bs]
        L = max(sum(enc[i].attention_mask) for i in ix)
        ids = np.array([enc[i].ids[:L] for i in ix], np.int64) if all(len(enc[i].ids) >= L for i in ix) else None
        if ids is None:
            ids = np.zeros((len(ix), L), np.int64)
            mask = np.zeros((len(ix), L), np.int64)
            for r, i in enumerate(ix):
                n = sum(enc[i].attention_mask)
                ids[r, :n], mask[r, :n] = enc[i].ids[:n], 1
        else:
            mask = np.array([enc[i].attention_mask[:L] for i in ix], np.int64)
        h = sess.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
        v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        out[ix] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return out


a = pd.read_csv(ART)
a["user"] = a.index.astype(str)
a["clean_title"] = (a.painting.astype(str).str.split("_", n=1).str[-1].str.replace(r"-\d{4}$", "", regex=True)
                    .str.replace("-", " ").map(norm))
kg = pd.read_csv(KG)
kg["clean_title"] = kg.artwork_label.map(norm)
kg = kg.drop_duplicates(["artwork_qid", "context_qid"]).reset_index(drop=True)
m = a.merge(kg[["artwork_qid", "artwork_label", "clean_title"]].drop_duplicates(), on="clean_title", how="inner")
print("KG", kg.artwork_qid.nunique(), "artworks", kg.context_qid.nunique(), "cards", len(kg), "links | matched rows", len(m), "comments", m.user.nunique())
cards = kg[["context_qid", "context_label", "relation_type", "summary_card"]].drop_duplicates("context_qid").reset_index(drop=True)
ce = encode(cards.summary_card.fillna(""))
pos = dict(zip(cards.context_qid, range(len(cards))))
u_utt = m.utterance.fillna("").drop_duplicates()
ue = encode(u_utt)
um = dict(zip(u_utt, range(len(u_utt))))
a2c = kg.groupby("artwork_qid").context_qid.apply(list).to_dict()
low = cards.context_label.astype(str).str.lower().tolist()
pairs, src = [], []
for r in m.itertuples():
    c = a2c[r.artwork_qid]
    ix = [pos[q] for q in c]
    text = "" if pd.isna(r.utterance) else r.utterance
    sim = ce[ix] @ ue[um[text]]
    lu = str(r.utterance).lower()
    sc = sorted(((float(s) + (0.25 if len(low[j]) > 3 and low[j] in lu else 0.0), q) for s, j, q in zip(sim, ix, c)), reverse=True)
    pairs += [(r.user, q) for _, q in sc[:3]]
    src += [r.clean_title] * len(sc[:3])
x = pd.DataFrame(pairs, columns=["user", "item"])
x["title"] = src
x = x.drop_duplicates(["user", "item"]).reset_index(drop=True)
core = tk.k_core(x, 5)
clean, uid, iid = tk.reindex(core)
for k, v in tk.data_card(clean).items():
    print(" ", k, v)
np.save(f"{OUT}/item_features.npy", ce[[pos[q] for q in iid]])
meta = cards.set_index("context_qid").loc[list(iid)].reset_index()
meta["item"] = np.arange(len(meta))
meta.to_csv(f"{OUT}/item_metadata.csv", index=False)
clean[["user", "item"]].to_csv(f"{OUT}/prepared_interactions.csv", index=False)
ut = clean.groupby("user").title.first().rename("title").to_frame()
ut["comment_row"] = uid
ut["utterance"] = a.utterance.reindex(ut.comment_row.astype(int)).values
ut.reset_index().to_csv(f"{OUT}/user_provenance.csv", index=False)

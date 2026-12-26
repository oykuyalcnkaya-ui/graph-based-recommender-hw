"""Fills the Week 12 one-pager (text fields, score table, chart and its embedded sheet) from runs/onepager."""
import io
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

SRC, OUT = sys.argv[1:3]
R = Path("runs/onepager")
res = pd.read_csv(R / "results.csv").set_index("model")
ex = json.load(open(R / "extras.json"))
t = pd.read_csv(R / "tests.csv").set_index(["a", "b"])
fr = json.load(open(R / "form_runs.json"))
con = ex["constraint"]["row"]
gain = t.loc[("Main model", "EASE")]
rows = [("MostPopular", res.loc["MostPopular"]), ("RecentPopular", None), ("ItemKNN", res.loc["ItemKNN"]), ("EASE", res.loc["EASE"]), ("Factorization", res.loc["iALS"]),
        ("Main", res.loc["Main model"]), ("Walk", res.loc["RP3beta"]), ("LightGCN", res.loc["LightGCN"]), ("Constrained", con)]
lay = pd.read_csv(R / "layers.csv", index_col=0).ndcg
F = ex["forensics"]
fl = pd.read_csv(R / "without_flags.csv").set_index("model")
h = [t.loc[("Main model", x)] for x in ("H1 without NeuMF", "H2 without random walk", "H3 without text")]
n = lambda v, k=3: f"{v:.{k}f}"
sg = lambda v, k=4: f"{v:+.{k}f}".replace("-", "−")
m = res.loc["Main model"]

TEXT = {
    "Project_title": "Recommending Context for Art",
    "Project_objective": "Art viewers get the ten context cards that best help them understand a painting.",
    "events": "45,040", "users": "3,563", "items": "221", "weeks": "n/a", "dataID": fr["data"],
    "trainEnd": "no dates", "validEnd": "no dates", "testEnd": "no dates", "cohort": "random; 2,382",
    "positive": "held-out cards; no time horizon", "catalog": "all 221 cards minus seen ones",
    "leakage": "no shared pairs; look-alike users remain", "diversity": "1 − MiniLM cosine within the list",
    "Model_5": "Factorization (iALS)", "Model_6": "Main (two-stage)", "Model_7": "Random walk (RP3β)",
    "baseline": "EASE", "gain": sg(gain["diff"]), "pairedInterval": f"[{sg(gain.lo)}, {sg(gain.hi)}]", "pairedTest": f"{gain.p_perm:.2f}, sign-flip",
    "pipeline": f"EASE keeps 200 cards; NeuMF, EASE, walk and text scores rank 10. Recall@200 {n(m.recall200)}, but 200 is 96% of unseen cards. "
                f"{m.train_s:.0f} s training per seed on CPU, {m.ms_per_user:.2f} ms per user.",
    "pipelineID": m.run,
    "ablation": f"Hypotheses written 23 December, before testing. NDCG change when removed: NeuMF {sg(-h[0]['diff'])}, walk {sg(-h[1]['diff'])}, text {sg(-h[2]['diff'])}. None is significant (Holm p ≥ {min(x.p_holm3 for x in h):.2f}).",
    "ablationID": res.run["H1 without NeuMF"],
    "graphTest": f"One component. LightGCN peaks at 2 layers ({n(lay[2])}) and first drops at 3 ({n(lay[3])}). Neither graph model beats EASE in any history group. "
                 f"Dropping flagged users: LightGCN {sg(fl['diff']['LightGCN'], 3)}, EASE {sg(fl['diff']['EASE'], 3)}.",
    "graphID": ex["graph"]["run"],
    "evidence": f"We used our own file, not an issued copy. Each user is one comment, from only {F['titles']} titles; {F['repeats_flagged']} repeat another user's exact cards. "
                f"Hit rate: popular cards {ex['hit_head']:.0%}, others {ex['hit_tail']:.0%}.",
    "evidenceID": F["run"],
    "ruleTest": f"Own rule until ours is assigned: at most 4 cards of one type. Chosen on validation from 8 caps; every list obeys. NDCG {n(m.ndcg)} to {n(con['ndcg'])}.",
    "ruleID": con["run"],
    "delivery": f"Draft submission.csv: {ex['submission_valid_users']:,} of 3,563 users have ten valid items. explain.py runs. CP2 and CP3 status: [add].",
    "deliveryID": fr["submission"],
    "tuning": f"Factorization: SVD (32 factors) to iALS (128 factors), validation NDCG {n(fr['svd32'])} to {n(fr['ials'])}. EASE stays at λ = 10 ({n(fr['ease'])}).",
    "tuneID": fr["tuning"],
    "Decision": f"Main model with the four-card cap: it costs {m.ndcg - con['ndcg']:.3f} NDCG and lifts card types per list from 3.9 to 4.8. "
                f"It only ties EASE, which is simpler. Check first: users with the same artwork title are in train and test. With whole titles held out, EASE falls from {n(res.ndcg['EASE'])} to {n(ex['title_holdout']['EASE'])}.",
}

z = zipfile.ZipFile(SRC)
files = {i.filename: z.read(i) for i in z.infolist() if not i.is_dir()}
doc = files["word/document.xml"].decode()


def fill(doc, tag, text):
    pat = re.compile(r"<w:sdt>(?:(?!<w:sdt>).)*?<w:tag w:val=\"" + tag + r"\"/>.*?</w:sdt>", re.S)
    k = pat.search(doc)
    assert k, tag
    s = k.group(0)
    s = s.replace("<w:showingPlcHdr/>", "")
    run = re.search(r"<w:sdtContent>(.*)</w:sdtContent>", s, re.S).group(1)
    size = re.search(r'<w:sz w:val="\d+"/>', run)
    keep = (size.group(0) if size else "")
    r = f'<w:r>{"<w:rPr>" + keep + "</w:rPr>" if keep else ""}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'
    s = s.replace(run, r)
    return doc[:k.start()] + s + doc[k.end():]


for k, v in TEXT.items():
    if k.endswith("ID"):
        v = v[:6]
    doc = fill(doc, k, v)

# score table: the row after each method label has six empty cells
tb = doc.index("Full-catalog results")
trs = [x for x in re.finditer(r"<w:tr [^>]*>.*?</w:tr>", doc[tb:], re.S)][1:10]
new = doc[tb:]
for tr, (name, r) in reversed(list(zip(trs, rows))):
    s = tr.group(0)
    cells = list(re.finditer(r"<w:tc>.*?</w:tc>", s, re.S))
    vals = ["", "", "", "", "", "no dates"] if r is None else [n(r[c]) for c in ("recall", "ndcg", "mrr", "coverage", "diversity")] + [r["run"][:6]]
    for c, v in reversed(list(zip(cells[1:7], vals))):
        if v:
            cell = c.group(0).replace("</w:p>", f'<w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:t>{v}</w:t></w:r></w:p>', 1)
            s = s[:c.start()] + cell + s[c.end():]
    new = new[:tr.start()] + s + new[tr.end():]
doc = doc[:tb] + new
files["word/document.xml"] = doc.encode()

# chart cache
ch = files["word/charts/chart1.xml"].decode()


def cache(vals):
    return (f'<c:ptCount val="{len(vals)}"/>' + "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in enumerate(vals) if v is not None))


def put(ch, ref, vals):
    pat = re.compile(r"(<c:f>" + re.escape(ref) + r"</c:f><c:numCache><c:formatCode>General</c:formatCode>)<c:ptCount val=\"\d+\"/>")
    assert pat.search(ch), ref
    return pat.sub(lambda k: k.group(1) + cache(vals), ch)


V = [None if r is None else (float(r["ndcg"]), float(r["ndcg_lo"]), float(r["ndcg_hi"])) for _, r in rows]
ch = put(ch, "Scores!$B$2:$B$10", [v and round(v[0], 4) for v in V])
ch = put(ch, "Scores!$E$2:$E$10", [v and 9 - i for i, v in enumerate(V)])
for i, v in enumerate(V):
    if v:
        ch = put(ch, f"Scores!$C${i + 2}:$D${i + 2}", [round(v[1], 4), round(v[2], 4)])
        ch = put(ch, f"Scores!$F${i + 2}:$G${i + 2}", [9 - i, 9 - i])
files["word/charts/chart1.xml"] = ch.encode()

# embedded sheet, so "Edit Data" shows the same numbers
xn = next(k for k in files if k.endswith(".xlsx"))
x = zipfile.ZipFile(io.BytesIO(files[xn]))
xf = {i.filename: x.read(i) for i in x.infolist() if not i.is_dir()}
sh = xf["xl/worksheets/sheet1.xml"].decode()
for i, v in enumerate(V):
    if v:
        for col, a in zip("BCD", v):
            sh, k = re.subn(rf'<c r="{col}{i + 2}" s="(\d+)" t="n"/>', rf'<c r="{col}{i + 2}" s="\1"><v>{round(a, 4)}</v></c>', sh)
            assert k == 1
        for col in "EFG":
            sh, k = re.subn(rf'(<c r="{col}{i + 2}" s="\d+") t="e">(<f>.*?</f>)<v>#N/A</v>', rf"\1>\2<v>{9 - i}</v>", sh)
            assert k == 1
xf["xl/worksheets/sheet1.xml"] = sh.encode()
bio = io.BytesIO()
with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED) as o:
    for k, v in xf.items():
        o.writestr(k, v)
files[xn] = bio.getvalue()
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as o:
    for k, v in files.items():
        o.writestr(k, v)
json.dump(TEXT, open(R / "form_text.json", "w"), indent=1, ensure_ascii=False)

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
R = Path(".")
res = pd.read_csv(R / "results.csv").set_index("model")
t = pd.read_csv(R / "tests.csv").set_index(["a", "b"])
X = json.load(open(R / "extras.json"))
m, con, lay = res.loc["Main"], res.loc["Constrained"], X["layers"]
gain = t.loc[("Main", "RP3beta")]
rows = [(k, res.loc[k]) for k in ("MostPopular", "RecentPopular", "ItemKNN", "EASE", "iALS", "Main", "RP3beta", "LightGCN", "Constrained")]
n = lambda v, k=3: f"{v:.{k}f}"
sg = lambda v, k=3: f"{v:+.{k}f}".replace("-", "−")
d = lambda x: sg(-t.loc[("Main", x), "diff"])
s1, rm, gr = X["stage1"], X["removed"], X["groups"]
TEXT = {
    "Project_title": "Recommending Context for Art",
    "Project_objective": "Given the artwork a person is viewing, rank the ten context cards that best help them understand it.",
    "events": "1.80M clicks", "users": "anonymous", "items": "1,526", "weeks": "52", "dataID": X["run_data"],
    "trainEnd": "421 art.", "validEnd": "105 art.", "testEnd": "534 art.", "cohort": "534 artworks",
    "positive": "reader clicks (358), article links (176)", "catalog": "all cards with an article",
    "leakage": "no test-artwork clicks used in training", "diversity": "card-type entropy, in bits",
    "Model_5": "Factorization (iALS)", "Model_6": "Main (final model)", "Model_7": "Random walk (RP3β)",
    "baseline": "RP3β", "gain": sg(gain["diff"]), "pairedInterval": f"[{sg(gain.lo)}, {sg(gain.hi)}]", "pairedTest": "<0.001, sign-flip",
    "pipeline": f"The knowledge graph gives about {s1['mean_cards']:.0f} cards per artwork; the final model ranks them, and RP3β fills lists under ten. "
                f"Recall: {s1['recall_kg']:.0%} with these cards, {X['recall200']:.0%} at 200. Cost: about 0.1 ms per artwork. No random seeds: every run gives the same lists.",
    "pipelineID": m.run,
    "ablation": f"NDCG change when removed: click type prior {d('without click type prior')}, text {d('without text similarity')}, PPR {d('without PPR')}, "
                f"type penalty {d('without MMR')}. All Holm p < 0.01.",
    "ablationID": res.run["without click type prior"],
    "graphTest": f"Three components, max core 18. LightGCN is best at 3 layers ({n(lay['3'])}) and drops at 4 ({n(lay['4'])}). "
                 f"It helps artworks with 15+ cards most ({n(gr['2']['LightGCN'])}, against {n(gr['0']['LightGCN'])} for 4–10 cards).",
    "graphID": X["run_graph"],
    "evidence": "In the old graph, 4,581 of 6,475 influence cards had no stated link, so we rebuilt them (IDs in removed_cards.csv, 641 artworks). "
                f"Putting the removed cards back lowers RP3β from {n(X['with_false_cards']['RP3beta'][1])} to {n(X['with_false_cards']['RP3beta'][0])}. "
                f"We find {X['hit_own_vs_other'][0]:.0%} of relevant linked cards but {X['hit_own_vs_other'][1]:.0%} of unlinked ones.",
    "evidenceID": X["run_forensics"],
    "ruleTest": f"Our own rule: at most {X['cap']} cards of one type, chosen on validation from eight caps. Lists that obey: {X['main_ok_at_cap']:.0%} to 100%. "
                f"NDCG {n(m.ndcg)} to {n(con.ndcg)}.",
    "ruleID": con.run,
    "delivery": "Draft of the final file, with the two-card rule: all 1,112 artworks have ten valid cards. The explain script runs.",
    "deliveryID": X["run_submission"],
    "tuning": f"Final model: adding reader-click weights per card type raises validation NDCG from {n(X['val_pow']['0'])} to {n(X['val_pow']['1'])}. "
              "Baselines were tuned on 105 validation artworks.",
    "tuneID": X["run_tuning"],
    "Decision": f"Use the final model with the two-card cap: only 0.001 lower NDCG, more varied lists ({m.diversity:.2f} to {con.diversity:.2f} bits). "
                f"Still to check: stage 1, because {X['hit_own_vs_other'][2]} of {X['hit_own_vs_other'][3]:,} relevant cards are not linked to their artwork in our graph, "
                f"and personal taste, because readers are anonymous. With 1,500 simulated visitors we only tie EASE (0.554 and 0.557, run {X['run_sim']}).",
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
    vals = ["", "", "", "", "", ""] if r is None else [n(r[c]) for c in ("recall", "ndcg", "mrr", "coverage", "diversity")] + [r["run"][:6]]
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

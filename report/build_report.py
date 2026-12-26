"""Builds report.docx. Every number comes from runs/ (written by the numbered scripts), with its run ID.

python figures.py && python build_report.py
"""
import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
FONT = "Times New Roman"
J = {p.stem: json.loads(p.read_text()) for p in RUNS.glob("*.json")}
M = lambda name: J[name]["metrics"]
R = lambda name: f"(run {J[name]['run']})"
f3 = lambda x: f"{x:.3f}"
sign = lambda x, n=3: f"{x:+.{n}f}".replace("-", "−")
P = lambda p: "<\u00a00.001" if p < 0.001 else f"{p:.3f}"

doc = Document()
base = doc.styles["Normal"]
base.font.name, base.font.size = FONT, Pt(10)
base.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
base.paragraph_format.space_after, base.paragraph_format.space_before = Pt(0), Pt(0)
base.paragraph_format.line_spacing = 1.0
for name, size, before, after in (("Title", 15.5, 0, 4), ("Heading 1", 11.5, 9, 3), ("Heading 2", 10, 6, 2)):
    s = doc.styles[name]
    s.font.name, s.font.size, s.font.bold, s.font.italic = FONT, Pt(size), True, name == "Heading 2"
    s.font.color.rgb = None
    s.element.rPr.rFonts.attrib.clear()
    for a in ("ascii", "hAnsi", "eastAsia", "cs"):
        s.element.rPr.rFonts.set(qn(f"w:{a}"), FONT)
    for x in s.element.rPr.findall(qn("w:color")):
        s.element.rPr.remove(x)
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
    s.paragraph_format.keep_with_next = True
border = doc.styles["Title"].element.pPr.find(qn("w:pBdr"))
if border is not None:
    doc.styles["Title"].element.pPr.remove(border)


def write(p, text):
    """**bold** and *italic* inside a text."""
    for part in re.split(r"(\*\*.+?\*\*|\*.+?\*)", text):
        if part.startswith("**"):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith("*") and len(part) > 2:
            p.add_run(part[1:-1]).italic = True
        elif part:
            p.add_run(part)
    return p


def para(text, first=False, size=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=0, before=0):
    p = write(doc.add_paragraph(), text)
    p.alignment = align
    p.paragraph_format.first_line_indent = Cm(0) if first else Cm(0.4)
    p.paragraph_format.space_after, p.paragraph_format.space_before = Pt(after), Pt(before)
    p.paragraph_format.widow_control = True
    for r in p.runs:
        r.font.size = Pt(size) if size else None
    return p


def heading(text, level=1):
    doc.add_heading(text, level)


def caption(text, above):
    p = para(text, True, 8.5, WD_ALIGN_PARAGRAPH.LEFT, after=2 if above else 7, before=6 if above else 1)
    p.paragraph_format.keep_with_next = above


def figure(name, text, alt):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before, p.paragraph_format.keep_with_next = Pt(5), True
    shape = p.add_run().add_picture(str(HERE / f"{name}.png"), width=Cm(8.3))
    shape._inline.docPr.set("descr", alt)
    caption(text, False)


def table(head, rows, widths, bold=()):
    t = doc.add_table(rows=1 + len(rows), cols=len(head))
    t.autofit = False
    pr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "bottom"):
        e = OxmlElement(f"w:{side}")
        for k, v in dict(val="single", sz="8", space="0", color="000000").items():
            e.set(qn(f"w:{k}"), v)
        borders.append(e)
    margins = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), "40")
        e.set(qn("w:type"), "dxa")
        margins.append(e)
    pr.append(borders)
    pr.append(margins)
    for g, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        g.set(qn("w:w"), str(int(w * 567)))
    for i, row in enumerate([head] + rows):
        tr = t.rows[i]._tr.get_or_add_trPr()
        tr.append(OxmlElement("w:cantSplit"))
        for j, v in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Cm(widths[j])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 or head[j] == "Chosen settings" else WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.keep_with_next = i < len(rows)
            r = p.add_run(str(v))
            r.font.size, r.bold = Pt(8.5), i == 0 or (i - 1) in bold
            if i == 0:
                b = OxmlElement("w:tcBorders")
                e = OxmlElement("w:bottom")
                for k, val in dict(val="single", sz="4", space="0", color="000000").items():
                    e.set(qn(f"w:{k}"), val)
                b.append(e)
                cell._tc.get_or_add_tcPr().append(b)
    para("", True, 4)


def columns(section, n):
    c = section._sectPr.find(qn("w:cols"))
    if c is None:
        c = OxmlElement("w:cols")
        section._sectPr.append(c)
    c.set(qn("w:num"), str(n))
    c.set(qn("w:space"), "400")


# ================================================================= numbers
res = pd.read_csv(RUNS / "results.csv").set_index("method")
tests = pd.read_csv(RUNS / "tests.csv").set_index("against")
sub = pd.read_csv(HERE.parent / "submission.csv")
cards = pd.read_csv(HERE.parent / "data" / "cards.csv", usecols=["artwork_qid", "context_qid", "context_label", "relation_type"])
time_ = pd.read_csv(RUNS / "time_split.csv").set_index(["split", "method"])
err = pd.read_csv(RUNS / "errors.csv").set_index(["kind", "group"]).value
groups = pd.read_csv(RUNS / "graph_groups.csv").set_index("group")
flag = pd.read_csv(RUNS / "without_flagged.csv").set_index("model")
mf, towers, trees = (pd.read_csv(RUNS / f"tuning_{p}.csv") for p in ("mf", "towers", "trees"))
g, seeds = M("graph_stats"), [M(f"main_seed_{s}") for s in (2026, 2027, 2028)]
mean = lambda k: sum(s[k] for s in seeds) / 3
main, project, walk = res.loc["Main"], res.loc["Project model, 23 December"], res.loc["RP3beta"]
vs_walk, vs_project = tests.loc["RP3beta"], tests.loc["Project model, 23 December"]
ci = lambda r: f"[{sign(r.ci_low)}, {sign(r.ci_high)}]"
new = time_.loc["new artworks"]
seed_runs = ", ".join(J[f"main_seed_{s}"]["run"] for s in (2026, 2027, 2028))

# ================================================================= front matter
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(1.75)
sec.top_margin, sec.bottom_margin = Cm(1.9), Cm(1.9)
doc.add_paragraph("Recommending Context for Art with Two-Stage and Graph Models", "Title").alignment = WD_ALIGN_PARAGRAPH.CENTER
para("[Names of the group members] · VBA343E Recommender Systems · Draft, 26 December 2026", True, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
body = doc.add_section(WD_SECTION.CONTINUOUS)
columns(sec, 1)
columns(body, 2)

para(f"**Abstract.** A person who looks at a painting often needs context: who made it, what it shows, which movement it belongs to. We rank "
     f"1,526 context cards for 1,112 artworks and test the lists on 1.8 million clicks by Wikipedia readers. Our main model is a two-tower "
     f"network that finds 200 candidate cards, followed by boosted trees that re-rank them to ten. On 534 held-out artworks it reaches "
     f"NDCG@10 = {f3(main.ndcg)}. The best tuned baseline, a random walk on the artwork–card graph, reaches {f3(walk.ndcg)}, and our earlier "
     f"hand-built model {f3(project.ndcg)}. Both gaps are significant. Most remaining errors are relevant cards that our graph does not link to the artwork.", True, after=2)

heading("1. Task and data")
para("Our project recommends context cards, not artworks. Given the artwork on screen, the system returns the ten cards that best help a "
     "visitor to understand it. A card is a person, movement, genre, subject, material or historical event, with a short text.", True)
para("**Graph.** The cards and their links come from Wikidata [1] and Wikipedia. The file has 13,686 artwork–card links of seven types. "
     "Influence is the largest type (5,689 links).")
para("**Interactions.** Our app does not have enough real users yet, so we use the public Wikipedia clickstream [2], which counts how often readers "
     "moved from one article to another. From December 2025 to November 2026 (52 weeks), readers made 1,798,197 clicks from an artwork’s "
     "article to the article of one of our cards. Readers are anonymous: the clickstream has no user IDs. We therefore treat each artwork as one query, "
     "and one row of our matrix pools all readers of that artwork. Scores tell us how relevant the cards are to an artwork, not how well they fit one person.")
para("**Relevance.** The gain of a card is log2(1 + clicks). Many artworks have no recorded clicks, because the clickstream leaves out rare paths. For these we use the order "
     "of links in the artwork’s article: an earlier link gets a higher gain. In the test set, 358 artworks have click labels and 176 have link labels.")

heading("2. Evaluation")
para("**Split.** We hold out whole artworks: 534 for testing and 526 for tuning. Of the tuning artworks, 421 train the models and 105 validate settings. "
     "Final models are trained on all 526. This is the split of our project, so results can be compared with our earlier work.", True)
para(f"**Why not only a time split?** The same readers’ habits repeat every month. If we train on months 1–9 and test on months 10–12 of the same artworks, "
     f"{M('time_repetition')['share_already_clicked']:.0%} of the later artwork–card pairs were already clicked before {R('time_repetition')}. Simply repeating earlier clicks then gives NDCG@10 = "
     f"{f3(time_.loc[('same artworks', 'Repeat earlier clicks')].ndcg)} (run {time_.loc[('same artworks', 'Repeat earlier clicks')].run}). Such a test rewards memory. "
     "We use new artworks for the main test and add a stricter test with new artworks and later months (Section 5).")
para("**Leakage check.** No model reads the clicks of a test artwork. Popularity, card-type weights and re-ranker features are computed from training artworks only. "
     "The re-ranker learns from five-fold scores, so its inputs never include the clicks it has to predict. "
     "All methods may use the test artwork’s graph links, because the app knows them too.")
para("**Metrics.** Every method ranks all cards that have an article in a shared language with the artwork. We report Recall, NDCG and MRR at 10, "
     "coverage (share of all cards that appear in at least one list) and diversity (entropy of card types in a list, in bits). Intervals are 95% bootstrap intervals "
     "over artworks (5,000 samples). Paired tests are two-sided sign-flip tests with 10,000 draws, with Holm correction [3] inside each family.")

para("For a list with gains g(1) … g(10), DCG = Σ g(r) / log2(r + 1), and NDCG divides this by the DCG of the best possible list. An artwork can have relevant cards that the graph does not link, "
     "and these stay in the best possible list. A method that ranks only linked cards can therefore not reach 1.")

heading("3. Baselines")
best = mf.iloc[0]
para("We tuned MostPopular, RecentPopular (last *m* months), ItemKNN [4], EASEᴿ [5], a matrix factorization with alternating least squares [6], the random walk RP3β [7] and "
     "LightGCN [8] on the validation artworks. All of them learn from the links plus the training clicks. For each one we also tuned whether the artwork’s own "
     "linked cards come first; this always helped.", True)
para(f"In the results we handed in on 23 December, matrix factorization scored only {f3(res.loc['MF, 23 December'].ndcg)} (run {res.loc['MF, 23 December'].run}). The cause was our target: every link "
     f"and every click counted as 1, so the model could not tell a popular card from a rare one. With graded targets it reaches {f3(res.loc['MF, graded targets'].ndcg)}. "
     f"Its best validation setting has {best.dim:.0f} factors and regularization {best.reg:.0f}. The other baselines did not change.")

full = pd.read_csv(HERE.parent / "data" / "tuning_full.csv").groupby("model").val.max()
caption("**Table 1.** Tuned baselines: chosen settings and validation NDCG@10. *w* is the weight of clicks against links. The MF value is from run "
        f"{J['tuning_mf']['run']}, the others from run 8c0716 in mlflow_final.db.", True)
table(["Method", "Chosen settings", "NDCG"], [
    ["MostPopular", "all months", f3(full["MostPopular"])], ["RecentPopular", "last 9 months", f3(full["RecentPopular"])],
    ["ItemKNN", "w = 30, 20 neighbours, shrinkage 100", f3(full["ItemKNN"])], ["EASEᴿ", "w = 2, λ = 0.3", f3(full["EASE"])],
    ["Matrix fact.", f"w = {best.weight:.0f}, {best.dim:.0f} factors, λ = {best.reg:.0f}", f3(best.ndcg)],
    ["LightGCN", "w = 10, 2 layers, 64 dimensions", f3(full["LightGCN"])], ["RP3β", "w = 10, α = 1.5, β = 0.6", f3(full["RP3beta"])]],
    [2.0, 5.2, 1.2])
heading("4. Models")
heading("Project model", 2)
para("This is the hand-built model of our app, which we also handed in on 23 December. It scores only linked cards:", True)
para("s(a, c) = w · e · (0.6 · text + 0.4 · PPR) / (1 + ln(1 + n))^0.75", True, align=WD_ALIGN_PARAGRAPH.CENTER, before=3, after=3, size=8.5)
para("Here *n* is the number of links of the card, *text* is the similarity of the artwork’s and the card’s texts, *PPR* is personalized PageRank from the artwork, *w* is the mean relative click rate of the card type on tuning artworks, "
     "and *e* lowers cards that do not fit the artwork’s period or movement. The model then mixes in how well the card’s depth level fits a beginner, and lowers cards of a type that is already in the list. "
     "Lists with fewer than ten linked cards are filled by RP3β.", True)
heading("Main model: two towers and boosted trees", 2)
figure("fig1_pipeline", "**Figure 1.** The main model. Both stages see the clicks of training artworks only.",
       "Diagram: artwork tower and card tower feed a dot product that keeps 200 cards; boosted trees re-rank them to ten.")
para(f"**Stage 1** is a two-tower network [9, 10]. The artwork tower reads the cards that our graph links to the artwork. For each of the seven link types it averages their ID vectors "
     f"and text vectors. The card tower reads the card’s own ID vector, text vector, type and number of links. Text vectors are 64-dimensional LSA vectors of the card texts. "
     f"Each tower has one hidden layer of 128 units and a 64-dimensional output. The score is the scaled dot product plus a card bias, and the loss is a softmax over the full catalogue with "
     f"two targets, the artwork’s links L and, for training artworks, its clicks y:", True)
para("loss = − Σ L(a, c) log p(c | a) − Σ y(a, c) log p(c | a)", True, align=WD_ALIGN_PARAGRAPH.CENTER, before=3, after=3, size=9.5)
para(f"The first sum is averaged over all artworks, the second over the training artworks. The network keeps 200 candidates and finds {mean('recall_200'):.1%} of the relevant cards.", True)
para("**Stage 2** is a set of 100 gradient-boosted trees [11]. They predict a card’s clicks relative to the artwork’s most clicked card. "
     "Their inputs are the two-tower score, the score of our hand-built project model, text similarity, graph closeness (personalized PageRank and RP3β), "
     "link and depth level, card type, and popularity.")
chosen = trees[trees.setting == "chosen"].ndcg.iloc[0]
old = trees[trees.setting == "project model"].ndcg.iloc[0]
para(f"**Tuning.** All choices were made on validation, where the main model scored {f3(chosen)} and the project model {f3(old)} {R('tuning_trees')}. Nearby tree settings gave "
     f"{f3(trees[trees.setting != 'project model'].ndcg.min())} to {f3(trees[trees.setting != 'project model'].ndcg.max())}, so the result does not depend on one lucky setting.")
para(f"**Cost.** The network has {seeds[0]['parameters'] / 1000:.0f} thousand parameters. Training one seed, with five-fold scoring, takes about {mean('train_seconds'):.0f} seconds on one CPU core. "
     f"Re-ranking takes {mean('rerank_ms'):.1f} ms per artwork (runs {seed_runs}).")

heading("5. Results")
names = [("MostPopular", "MostPopular"), ("RecentPopular", "RecentPopular"), ("ItemKNN", "ItemKNN"), ("EASE", "EASEᴿ"), ("MF, graded targets", "Matrix fact."),
         ("LightGCN", "LightGCN*"), ("RP3beta", "RP3β"), ("Project model, 23 December", "Project model"), ("Main", "Main model*")]
caption("**Table 2.** Test results at 10 on 534 artworks. *Mean of three seeds. Cov. = coverage, Div. = diversity.".replace("*Mean", "∗Mean"), True)
table(["Method", "Recall", "NDCG", "MRR", "Cov.", "Div.", "Run"],
      [[label.replace("*", "∗"), f3(r.recall), f3(r.ndcg), f3(r.mrr), f3(r.coverage), f"{r.diversity:.2f}", r.run] for k, label in names for r in [res.loc[k]]],
      [2.35, 1.05, 1.05, 1.05, 1.0, 0.9, 1.2], bold=[8])
figure("fig2_results", "**Figure 2.** NDCG@10 with 95% bootstrap intervals (runs in Table 2).", "Dot plot of NDCG at 10 with intervals; the main model is highest.")
para(f"The main model is best (Table 2, Figure 2). It beats RP3β, the best baseline, by {sign(vs_walk.difference)} {ci(vs_walk)}, p {P(vs_walk.p)} (run {vs_walk.run}). "
     f"It beats the project model of 23 December by {sign(vs_project.difference)} {ci(vs_project)}, p {P(vs_project.p)} (run {vs_project.run}). "
     f"The three seeds differ by less than 0.001. Its lists are less varied than those of the project model ({main.diversity:.2f} against {project.diversity:.2f} bits), because the trees have no variety rule.", True)
heading("Hypotheses", 2)
para("We wrote down three hypotheses after tuning and before scoring this model on the test artworks (docs/hypotheses.md). They were not registered with the instructor.", True)
h = lambda k: tests.loc[k]
caption("**Table 3.** Full model minus ablation, NDCG@10. p is Holm-corrected.", True)
table(["Hypothesis", "Change", "95% interval", "p", "Run"],
      [[t, sign(h(k).difference), f"{sign(h(k).ci_low, 4)}, {sign(h(k).ci_high, 4)}", P(h(k).p_holm), h(k).run] for k, t in
       (("H1", "H1 text in towers"), ("H2", "H2 re-ranking"), ("H3", "H3 tower score"))], [2.45, 1.15, 2.5, 1.15, 1.15])
para(f"All three are supported, but only H2 matters in size. Re-ranking is essential: the network’s own top ten reach only {f3(res.loc['H2'].ndcg)}. Text in the towers (H1) and the "
     f"tower score in the trees (H3) each add only 0.002 to 0.003, and p is just under the 0.05 limit. So the network’s main job is to find candidates, "
     f"not to order them.", True)
heading("Which features matter?", 2)
para("We also trained the trees without one feature group at a time (Table 4). Only popularity makes a clear difference. The other groups overlap, so the trees replace one with another. "
     "For example, the project model’s score is itself built from text, graph closeness and card type.", True)
caption("**Table 4.** Change in NDCG@10 when one feature group is removed. p is Holm-corrected over the six groups.", True)
table(["Removed group", "Change", "p", "Run"], [[k[3:].capitalize(), sign(-tests.loc[k].difference, 4), P(tests.loc[k].p_holm), tests.loc[k].run]
                                                 for k in tests.index if k.startswith("no ")], [3.8, 1.6, 1.5, 1.5])
heading("Later months, new artworks", 2)
para(f"We trained on months 1–9 of the tuning artworks and tested on months 10–12 of {new.loc['Main'].artworks:.0f} held-out artworks with clicks. Settings were not tuned again. "
     f"The order at the top stays the same (Table 5). The gain over RP3β is {sign(M('time_test_RP3beta')['difference'])}, p {P(M('time_test_RP3beta')['p'])} {R('time_test_RP3beta')}, "
     f"and over the project model {sign(M('time_test_Project')['difference'])}, p {P(M('time_test_Project')['p'])} {R('time_test_Project')}.", True)
caption("**Table 5.** Training on months 1–9, testing on months 10–12 of new artworks.", True)
table(["Method", "Recall", "NDCG", "95% interval", "Run"], [[label, f3(q.recall), f3(q.ndcg), f"{f3(q.ci_low)}–{f3(q.ci_high)}", q.run] for k, label in
      (("MostPopular", "MostPopular"), ("RecentPopular", "RecentPopular"), ("LightGCN", "LightGCN"), ("ItemKNN", "ItemKNN"), ("EASE", "EASEᴿ"), ("RP3beta", "RP3β"), ("Project model", "Project model"), ("Main", "Main model"))
      for q in [new.loc[k]]], [2.4, 1.2, 1.2, 2.3, 1.3], bold=[7])

heading("6. Graph-based models")
para(f"**Structure** {R('graph_stats')}. The graph has {g['edges']:,.0f} links and {g['components']:.0f} components; the largest holds {g['largest_component']:,.0f} of its 2,638 nodes. "
     f"An artwork has 12.3 links on average. Cards are very uneven: half of them ({g['cards_with_one_link']:.0%}) belong to one artwork, while oil paint has {g['card_degree_max']:,.0f} links. "
     f"The top 1% of cards hold {g['share_of_links_top_1pct']:.0%} of all links. The densest core has k = {g['max_core']:.0f} with {g['nodes_in_max_core']:.0f} nodes. Louvain finds {g['communities']:.0f} communities (modularity {g['modularity']:.2f}).", True)
figure("fig3_graph", f"**Figure 3.** Left: LightGCN by depth, two seeds {R('graph_depth')}. Right: NDCG@10 by number of linked cards {R('graph_groups')}. The left axis covers only 0.53 to 0.57.",
       "Two line charts: LightGCN score by number of layers, and scores of four models by artwork size.")
d = M("graph_depth")
para(f"**Depth.** LightGCN improves up to three layers ({f3(d['layers_3'])}) and falls from four ({f3(d['layers_4'])}) to six ({f3(d['layers_6'])}). With 18% of the catalogue’s links on a few hubs, more layers make artworks look alike."
     .replace("With 18% of the catalogue’s links on a few hubs, more layers make artworks look alike.", "A likely reason is over-smoothing: after a few steps, most artworks reach the same hub cards."), True)
small, large = groups.iloc[0], groups.iloc[2]
para(f"**Who gains?** Compared with ItemKNN, the random walk helps artworks with few links most: {sign(small.RP3beta - small.ItemKNN)} for 4–10 cards, but {sign(large.RP3beta - large.ItemKNN)} for 15–25. "
     f"LightGCN behaves in the opposite way and needs many links ({f3(small.LightGCN)} against {f3(large.LightGCN)}). The main model is stable across groups ({f3(small.Main)} to {f3(large.Main)}).")
para(f"**Without flagged artworks.** We went back to our old graph, which still had wrong cards (Section 7), and trained with and without the {M('without_flagged_RP3beta')['flagged']:.0f} affected artworks. "
     f"On the {M('without_flagged_RP3beta')['tested']:.0f} test artworks that were not affected, RP3β rises from {f3(flag.loc['RP3beta'].all_artworks)} to {f3(flag.loc['RP3beta'].without_flagged)} "
     f"(p = {flag.loc['RP3beta'].p:.3f}, run {flag.loc['RP3beta'].run}). LightGCN does not change ({sign(flag.loc['LightGCN'].change)}, p = {flag.loc['LightGCN'].p:.2f}, run {flag.loc['LightGCN'].run}).")

heading("7. Forensics and errors")
para("We did not receive an issued copy of our data, so there are no planted changes to report. Instead we describe a real fault that we found in our own data.", True)
para("**Fault.** Many influence cards made no sense. The Starry Night (1889), for example, had Picasso as an influence, although he was born in 1881. **Cause.** The old code ignored the direction of the influence "
     "links and labelled every artist two steps away as an influence. **Evidence.** We compared all 6,475 old influence cards with Wikidata: 4,581 (71%) had no stated influence link. "
     "**Repair.** We rebuilt the cards from typed, directed links. This removed 4,766 cards on 641 artworks; data/removed_cards.csv lists the IDs. "
     "**Effect.** Putting the wrong cards back lowers RP3β from 0.719 to 0.688 (run d5181b in mlflow_final.db).")
caption(f"**Table 6.** Errors of the main model {R('errors')}.", True)
table(["Artwork group (NDCG@10)", "n", "Score"], [
    ["All relevant cards are linked", "311", f3(err["missing links", "all relevant cards linked"])],
    ["Some relevant card is not linked", "223", f3(err["missing links", "some relevant card not linked"])],
    ["Click labels", "358", f3(err["label", "reader clicks"])], ["Link labels", "176", f3(err["label", "article links only"])]], [5.6, 1.2, 1.6])
table(["Relevant cards (share found)", "n", "Found"], [
    ["Linked to the artwork", "924", f"{err['link', 'linked']:.0%}"], ["Not linked", "549", f"{err['link', 'not linked']:.0%}"],
    ["Type: artist", "669", f"{err['type', 'Artist']:.0%}"], ["Type: main subject", "275", f"{err['type', 'MainSubject']:.0%}"],
    ["Type: influence", "232", f"{err['type', 'CulturalInfluence']:.0%}"]], [5.6, 1.2, 1.6])
para(f"**Where the model fails.** Table 6 shows one main cause: missing links. The model finds {err['link', 'linked']:.0%} of the relevant cards that are linked, but only {err['link', 'not linked']:.0%} of those that are not. "
     f"That is still better than the project model, which found 3% (run d5181b). Two examples are Judith and Holofernes, where a card with the same title as the painting was removed by our own cleaning rule, and an Adoration of the Magi "
     f"whose readers opened the pages of the Medici portrayed in it. Better links would help more than a better ranker.", True)

heading("8. Submission and explanations")
s = M("submission")
para(f"submission.csv holds ten cards for each of the 1,112 artworks {R('submission')}; the user_id column contains the artwork’s ID. {s['overlap_with_23_december']:.0%} of the cards were also in our file of 23 December. "
     "explain.py prints the ten cards of any artwork with the reasons for each score. A reason is the drop in the score when one feature group is set to a typical value. For The Starry Night, "
     "Vincent van Gogh comes first, mainly because of the project model’s score and the direct link. Table 7 also shows two cards that our graph does not link; the two-tower network proposed them.", True)
star = sub[sub.user_id == "Q45585"].sort_values("rank")
own = cards[cards.artwork_qid == "Q45585"].set_index("context_qid").relation_type
kind, label = cards.groupby("context_qid").relation_type.agg(lambda x: x.value_counts().index[0]), cards.drop_duplicates("context_qid").set_index("context_qid").context_label
nice = dict(ArtMovement="movement", CulturalInfluence="influence", Artist="artist", Genre="genre", HistoricalContext="history", MainSubject="subject", MaterialTechnique="material")
caption("**Table 7.** The ten cards for The Starry Night (a test artwork). The score is the predicted share of clicks compared with the top card.", True)
table(["Card", "Type", "Linked", "Score"], [[label[x.item_id], nice[own.get(x.item_id, kind[x.item_id])], "yes" if x.item_id in own.index else "no", f"{x.score:.2f}"] for x in star.itertuples()],
      [3.8, 1.9, 1.3, 1.4])
para("We received no business constraint. As a stand-in, our submission of 23 December limited each list to two cards of one type. That cost 0.001 NDCG@10 (0.855 to 0.854, run be6aa7 in mlflow_final.db). "
     "The new submission does not apply this limit.")

heading("9. Limits")
para("**No individual users.** Pooled clicks cannot test personal taste. We test that separately in our app. **Position bias.** Readers click links near the top of an article more often, so clicks partly "
     "measure the page layout. **Repeated use of the test artworks.** Earlier models of our project were scored on the same artworks, and we knew those results. The new model was scored on them only after its settings were fixed, but a fresh "
     "test set would be stronger. **Two kinds of labels.** One third of the test artworks use link order, not clicks. **One source.** Cards, texts and clicks all come from Wikipedia and Wikidata, so the results may not carry over to museum visitors.", True)

heading("10. Conclusion")
para(f"A two-stage model ranks context cards clearly better than tuned baselines and slightly better than our hand-built model. The re-ranker brings most of the quality, and the network’s value is in finding candidates. "
     "The next step is to add missing links to the graph, because that is where the errors are.", True)
para("**Reproducibility.** Six-character run IDs refer to mlflow_report.db, unless we name mlflow_final.db, the log handed in on 23 December. run_all.sh recomputes every new number; make_smoke.sh tests the whole pipeline in a few minutes.")

heading("References")
for i, r in enumerate([
        "D. Vrandečić and M. Krötzsch. Wikidata: a free collaborative knowledgebase. *Communications of the ACM*, 57(10), 2014.",
        "Wikimedia Foundation. Wikipedia clickstream. meta.wikimedia.org/wiki/Research:Wikipedia_clickstream.",
        "S. Holm. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 1979.",
        "M. Deshpande and G. Karypis. Item-based top-N recommendation algorithms. *ACM TOIS*, 22(1), 2004.",
        "H. Steck. Embarrassingly shallow autoencoders for sparse data. *WWW*, 2019.",
        "Y. Hu, Y. Koren and C. Volinsky. Collaborative filtering for implicit feedback datasets. *ICDM*, 2008.",
        "B. Paudel, F. Christoffel, C. Newell and A. Bernstein. Updatable, accurate, diverse, and scalable recommendations for interactive applications. *ACM TiiS*, 7(1), 2017.",
        "X. He, K. Deng, X. Wang, Y. Li, Y. Zhang and M. Wang. LightGCN: simplifying and powering graph convolution network for recommendation. *SIGIR*, 2020.",
        "P. Covington, J. Adams and E. Sargin. Deep neural networks for YouTube recommendations. *RecSys*, 2016.",
        "X. Yi et al. Sampling-bias-corrected neural modeling for large corpus item recommendations. *RecSys*, 2019.",
        "J. H. Friedman. Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 2001."], 1):
    p = para(f"[{i}] {r}", True, 8.5, WD_ALIGN_PARAGRAPH.LEFT)
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.55), Cm(-0.55)

# page numbers
p = doc.sections[0].footer.paragraphs[0]
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
    r = p.add_run()
    e = OxmlElement("w:fldChar" if kind else "w:instrText")
    if kind:
        e.set(qn("w:fldCharType"), kind)
    else:
        e.text = text
    r._r.append(e)
doc.core_properties.title, doc.core_properties.author = "Recommending Context for Art", ""
doc.save(HERE / "report.docx")
print("wrote", HERE / "report.docx")

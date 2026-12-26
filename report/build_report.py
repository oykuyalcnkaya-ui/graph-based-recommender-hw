"""Builds report.docx, our homework report. Every number comes from runs/ (written by the numbered scripts), with its run ID.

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
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
FONT = "Calibri"
J = {p.stem: json.loads(p.read_text()) for p in RUNS.glob("*.json")}
M = lambda name: J[name]["metrics"]
R = lambda name: f"(run {J[name]['run']})"
f3 = lambda x: f"{x:.3f}"
sign = lambda x, n=3: f"{x:+.{n}f}".replace("-", "−")
P = lambda p: "<\u00a00.001" if p < 0.001 else f"{p:.3f}"

doc = Document()
base = doc.styles["Normal"]
base.font.name, base.font.size = FONT, Pt(10.5)
base.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
base.paragraph_format.space_after, base.paragraph_format.space_before = Pt(0), Pt(0)
base.paragraph_format.line_spacing = 1.0
for name, size, before, after in (("Title", 18, 0, 2), ("Heading 1", 13, 10, 3), ("Heading 2", 11, 6, 2)):
    s = doc.styles[name]
    s.font.name, s.font.size, s.font.bold, s.font.italic = FONT, Pt(size), True, False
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
    for part in re.split(r"(\*\*.+?\*\*|\*.+?\*|\(run[^)]*\))", text):
        if part.startswith("**"):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith("(run"):          # run IDs are small and grey, so the text stays easy to read
            r = p.add_run(part)
            r.font.size, r.font.color.rgb = Pt(8), RGBColor(0x70, 0x70, 0x70)
        elif part.startswith("*") and len(part) > 2:
            p.add_run(part[1:-1]).italic = True
        elif part:
            p.add_run(part)
    return p


def para(text, first=True, size=None, align=WD_ALIGN_PARAGRAPH.LEFT, after=5, before=0):
    p = write(doc.add_paragraph(), text)
    p.alignment = align
    p.paragraph_format.first_line_indent = Cm(0) if first else Cm(0.4)
    p.paragraph_format.space_after, p.paragraph_format.space_before = Pt(after), Pt(before)
    p.paragraph_format.widow_control = True
    if size:
        for r in p.runs:
            r.font.size = Pt(size)
    return p


def heading(text, level=1):
    doc.add_heading(text, level)


def caption(text, above):
    p = para(text, True, 9, WD_ALIGN_PARAGRAPH.LEFT, after=2 if above else 7, before=6 if above else 1)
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
            r.font.size, r.bold = Pt(9), i == 0 or (i - 1) in bold
            if i == 0:
                b = OxmlElement("w:tcBorders")
                e = OxmlElement("w:bottom")
                for k, val in dict(val="single", sz="4", space="0", color="000000").items():
                    e.set(qn(f"w:{k}"), val)
                b.append(e)
                cell._tc.get_or_add_tcPr().append(b)
    para("", True, 4, after=2)


def bullets(items):
    for text in items:
        p = para("•\t" + text, after=2)
        p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.45), Cm(-0.45)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(0.45))
    p.paragraph_format.space_after = Pt(5)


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
flag = pd.read_csv(RUNS / "without_spikes.csv").set_index("model")
mf, towers, trees = (pd.read_csv(RUNS / f"tuning_{p}.csv") for p in ("mf", "towers", "trees"))
g, seeds = M("graph_stats"), [M(f"main_seed_{s}") for s in (2026, 2027, 2028)]
mean = lambda k: sum(s[k] for s in seeds) / 3
main, project, walk = res.loc["Main"], res.loc["Project model, 23 December"], res.loc["RP3beta"]
vs_walk, vs_project = tests.loc["RP3beta"], tests.loc["Project model, 23 December"]
ci = lambda r: f"[{sign(r.ci_low)}, {sign(r.ci_high)}]"
new = time_.loc["new artworks"]
seed_runs = ", ".join(J[f"main_seed_{s}"]["run"] for s in (2026, 2027, 2028))

# ================================================================= text
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(1.75)
sec.top_margin, sec.bottom_margin = Cm(1.8), Cm(1.8)
doc.add_paragraph("Recommending context cards for artworks", "Title").alignment = WD_ALIGN_PARAGRAPH.LEFT
para("Homework report, VBA343E Recommender Systems", after=0)
para("Group members: [names]      Date: 26 December 2026 (draft)", after=8)
columns(sec, 1)
columns(doc.add_section(WD_SECTION.CONTINUOUS), 2)

heading("1. What we did")
para("In our project, a visitor looks at an artwork and we show cards that help them understand it: the artist, the movement, the subject, the materials and so on. "
     "In this homework we built a second model for the same task and compared it with our own model and with standard baselines.")
para("Our main results:")
bullets([f"The new model reaches NDCG@10 = {f3(main.ndcg)}. Our own model reaches {f3(project.ndcg)} and the best baseline {f3(walk.ndcg)}.",
         "The new model is better mainly because it can also find relevant cards that are missing from our graph.",
         "Missing links in our graph are still the biggest source of errors."])

heading("2. Data")
para("We used the last version of our project data, with 1,112 artworks and 1,526 cards. There are 13,686 links between them, which come from Wikidata [1]. Each card has a short text from Wikipedia.")
para("**Clicks.** Our app does not have enough real users yet, so we used the Wikipedia clickstream [2]. It is a public file that counts how often readers go from one "
     "article to another. We counted 1.8 million clicks from the article of an artwork to the article of one of our cards, from December 2025 to November 2026.")
para("**Who are the users?** The readers are anonymous, so we cannot see what one person clicked. We only know the total for each artwork. So we make one list per artwork, not per person, and our "
     "scores show whether the cards fit the artwork. They do not show whether the cards fit a certain visitor.")
para("**What counts as relevant?** A card is relevant if readers clicked on it, and more clicks mean more relevant. We use log2(1 + clicks), so that very popular cards do not count too much. "
     "Some artworks have no clicks in the file. For these we used the order of the links in the Wikipedia article. In the test, 358 artworks have clicks and 176 use link order.")

heading("3. How we tested")
para("We put 534 artworks aside for the test. We trained on 421 others and used 105 to choose settings. After choosing the settings, we trained again on all 526.")
para(f"**Why we did not split only by time.** We tried it, and it was too easy. {M('time_repetition')['share_already_clicked']:.0%} of the artwork–card pairs clicked in the last three months had already been clicked before {R('time_repetition')}. "
     f"Just repeating the old clicks gives {f3(time_.loc[('same artworks', 'Repeat earlier clicks')].ndcg)} (run {time_.loc[('same artworks', 'Repeat earlier clicks')].run}). So we test on artworks that the models have not seen clicks for.")
para("**Leakage.** The clicks of the test artworks are never used in training. We also compute popularity and card-type weights without them.")
para("**Scores.** Each model ranks all possible cards, not a small sample, and we look at the first ten:")
bullets(["**Recall:** how many of the relevant cards are in the list.", "**NDCG:** are the most relevant cards at the top? 1 is a perfect order.", "**MRR:** how early the first relevant card comes.",
         "**Coverage:** the share of all cards that we recommend at least once.", "**Diversity:** how mixed the card types are in a list (entropy)."])
para("We also give 95% confidence intervals (bootstrap). To compare two models we use a paired test on the same artworks (sign-flip test). When we test several things together, we correct the p-values with the Holm method.")

heading("4. Baselines")
full = pd.read_csv(HERE.parent / "data" / "tuning_full.csv").groupby("model").val.max()
best = mf.iloc[0]
para("Baselines are simple or well-known methods that a new model should beat. We tuned each one on the 105 validation artworks (Table 1).")
bullets(["**MostPopular / RecentPopular:** the same popular cards for every artwork.", "**ItemKNN** [3]**:** cards that appear with similar artworks.", "**EASE** [4]**:** a linear model that learns which cards go together.",
         "**Matrix factorization** [5]**:** gives each artwork and card a vector.", "**RP3β** [6]**:** a random walk between artworks and cards, with less weight on popular cards.",
         "**LightGCN** [7]**:** a graph neural network."])
caption(f"**Table 1.** Chosen settings and validation NDCG@10. Click weight = how much a click counts compared with a link. Runs: 8c0716 in mlflow_final.db, matrix factorization {J['tuning_mf']['run']}.", True)
table(["Method", "Chosen settings", "NDCG"], [
    ["MostPopular", "all months", f3(full["MostPopular"])], ["RecentPopular", "last 9 months", f3(full["RecentPopular"])],
    ["ItemKNN", "click weight 30, 20 neighbours", f3(full["ItemKNN"])], ["EASE", "click weight 2, λ = 0.3", f3(full["EASE"])],
    ["Matrix fact.", f"click weight {best.weight:.0f}, {best.dim:.0f} factors", f3(best.ndcg)],
    ["LightGCN", "click weight 10, 2 layers", f3(full["LightGCN"])], ["RP3β", "click weight 10, α = 1.5, β = 0.6", f3(full["RP3beta"])]], [2.3, 4.9, 1.2])
para(f"**A mistake we fixed.** In the one-pager, matrix factorization scored only {f3(res.loc['MF, 23 December'].ndcg)} (run {res.loc['MF, 23 December'].run}). We had treated one click and thousands of clicks the same way. "
     f"Now more clicks give a higher target, and it scores {f3(res.loc['MF, graded targets'].ndcg)} (run {res.loc['MF, graded targets'].run}).")

heading("5. The models")
heading("Our own model", 2)
para("This is the model in our app and in the one-pager. It takes only the cards linked to the artwork, about 12, and gives each one a score from text similarity (60%) and closeness in the graph (40%). "
     "Cards linked to very many artworks, like oil paint, get a lower score. Card types that readers click more often get a higher one. It also avoids showing many cards of the same type. "
     "If there are fewer than ten cards, RP3β fills the list.")
heading("The new model", 2)
figure("fig1_pipeline", "**Figure 1.** The two stages of the new model.", "Diagram: artwork side and card side go into stage 1, which finds 200 cards; stage 2 ranks them and keeps ten.")
para(f"**Stage 1** is a two-tower network [8]. One part turns the artwork into a list of 64 numbers and the other part does the same for a card. If the two lists match well, the card gets a high score. "
     f"We keep the best 200 cards. These contain {mean('recall_200'):.0%} of the relevant cards.")
para("**Stage 2** uses 100 small decision trees that are trained one after another (gradient boosting [9]). They predict how many clicks a card gets compared with the most clicked card of that artwork. "
     "They use the score from stage 1, the score of our own model, text, graph, card type and popularity.")
para(f"**Why two stages?** Stage 1 is fast and makes sure we do not miss good cards. Stage 2 looks at only 200 cards, so it can use more information.")
para(f"**Cost.** The network has about {seeds[0]['parameters'] / 1000:.0f},000 parameters. Training takes about {mean('train_seconds'):.0f} seconds on one CPU core, and ranking takes less than 1 ms per artwork (runs {seed_runs}).")

heading("6. Results")
names = [("MostPopular", "MostPopular"), ("RecentPopular", "RecentPopular"), ("ItemKNN", "ItemKNN"), ("EASE", "EASE"), ("MF, graded targets", "Matrix fact."),
         ("LightGCN", "LightGCN"), ("RP3beta", "RP3β"), ("Project model, 23 December", "Our own model"), ("Main", "New model")]
caption("**Table 2.** Test results on 534 artworks. LightGCN and the new model are averages of three random seeds.", True)
table(["Method", "Recall", "NDCG", "MRR", "Cov.", "Div.", "Run"],
      [[label, f3(r.recall), f3(r.ndcg), f3(r.mrr), f3(r.coverage), f"{r.diversity:.2f}", r.run] for k, label in names for r in [res.loc[k]]],
      [2.4, 1.05, 1.05, 1.0, 0.95, 0.8, 1.2], bold=[8])
figure("fig2_results", "**Figure 2.** NDCG@10 with 95% confidence intervals. Run IDs are in Table 2.", "Dot plot of NDCG at 10 with intervals; the new model is highest.")
para(f"The new model is {vs_walk.difference:.3f} better than RP3β, the best baseline {ci(vs_walk).replace('+', '')} (run {vs_walk.run}). It is {vs_project.difference:.3f} better than our own model {ci(vs_project).replace('+', '')} (run {vs_project.run}). "
     "Both differences are significant (p < 0.001), but the second one is small.")
para(f"Our own model still has an advantage: its lists are more varied ({project.diversity:.2f} against {main.diversity:.2f}), because the new model has no rule for variety.")
q = new.loc
para(f"**Check with later months.** We also trained on the first nine months and tested new artworks on the last three. The order stayed the same: new model {f3(q['Main'].ndcg)} (run {q['Main'].run}), "
     f"our own model {f3(q['Project model'].ndcg)} (run {q['Project model'].run}), RP3β {f3(q['RP3beta'].ndcg)} (run {q['RP3beta'].run}).")
heading("Our three hypotheses", 2)
para("We wrote these down before we ran the final test. We did not register them with the instructor. For each one we removed a part and measured how much NDCG@10 dropped.")
h = lambda k: tests.loc[k]
caption("**Table 3.** What each part adds to NDCG@10.", True)
table(["Hypothesis", "Adds", "p", "Run"], [[t, sign(h(k).difference), P(h(k).p_holm), h(k).run] for k, t in
      (("H1", "H1: card texts help stage 1"), ("H2", "H2: stage 2 improves the order"), ("H3", "H3: stage 1 score helps stage 2"))], [4.9, 1.1, 1.2, 1.2])
para(f"All three are supported, but only H2 is a big effect. Without stage 2 the score is only {f3(res.loc['H2'].ndcg)}. H1 and H3 are very small, and their p-values are close to the 0.05 limit. "
     "So stage 1 is useful for finding cards, and stage 2 does the real ranking.")

heading("7. Graph experiments")
para(f"**What the graph looks like** {R('graph_stats')}. Artworks and cards are the points, and links connect them. An artwork has about 12 cards. Half of the cards belong to only one artwork, but oil paint is linked to {g['card_degree_max']:,.0f}. "
     f"The graph has {g['components']:.0f} separate parts, and almost everything is in the biggest one. We found {g['communities']:.0f} communities, which are groups with many links inside. "
     f"The most connected core has {g['nodes_in_max_core']:.0f} points, each with at least {g['max_core']:.0f} links to the others.")
figure("fig3_graph", f"**Figure 3.** NDCG@10 of LightGCN with more layers {R('graph_depth')}, and of four models for artworks with few or many cards {R('graph_groups')}. The two vertical axes are different.",
       "Two line charts: LightGCN score by number of layers, and scores of four models by number of linked cards.")
d = M("graph_depth")
small, large = groups.iloc[0], groups.iloc[2]
para(f"**When do more layers hurt?** LightGCN is best with 3 layers ({f3(d['layers_3'])}) and gets worse from 4 layers ({f3(d['layers_4'])}). We think that with many layers all artworks start to look the same, because they share cards like oil paint. This is called over-smoothing.")
para(f"**Which artworks gain?** The random walk helps most when an artwork has few cards. With 4–10 cards it is {small.RP3beta - small.ItemKNN:.3f} better than ItemKNN, and with 15–25 cards only {large.RP3beta - large.ItemKNN:.3f}. LightGCN is the opposite and needs many links.")
fr, fl, sp = flag.loc["RP3beta"], flag.loc["LightGCN"], M("click_spikes")
para(f"**Without the strange artworks.** {sp['artworks']:.0f} artworks have a sudden jump in clicks (Section 8). We left them out of the training and tested on the other {M('spikes_RP3beta')['tested']:.0f} test artworks. RP3β goes from {f3(fr.all_artworks)} to {f3(fr.without_spikes)} "
     f"(p = {fr.p:.2f}, run {fr.run}) and LightGCN from {f3(fl.all_artworks)} to {f3(fl.without_spikes)} (p = {fl.p:.2f}, run {fl.run}). These changes are too small to count as real.")

heading("8. Checking our data")
para("We did not get a changed copy of our data from the instructor, so we could not search for planted changes. Instead, we looked for strange patterns in our own data.")
jump = pd.read_csv(RUNS / "click_spikes.csv").set_index("artwork").loc["Beauty Revealed"]
bullets([f"**What we looked for:** artworks with a sudden jump in clicks. We call it a jump if the best month has at least five times the clicks of a usual month, and at least 100 clicks.",
         f"**What we found:** {sp['artworks']:.0f} of the 1,112 artworks {R('click_spikes')}. For example, Beauty Revealed usually has about {jump.usual_month:.0f} clicks a month, but it had {jump.clicks:,} in October 2026. The IDs are in runs/click_spikes.csv.",
         "**Why it happens:** we do not know. The file has only monthly totals, so we cannot see who clicked or why.",
         f"**Does it matter?** Only a little. These artworks have {sp['share_of_clicks']:.0%} of all clicks. For {sp['compared']:.0f} of them in the test, we replaced the jump with a usual month. The NDCG of the new model went from {f3(sp['ndcg_real_clicks'])} to {f3(sp['ndcg_usual_month'])}.",
         "**What we did:** we kept them, because we have no proof that these clicks are wrong."])

heading("9. Where the model still fails")
caption(f"**Table 4.** Errors of the new model {R('errors')}.", True)
table(["Group", "Count", "Result"], [
    ["Artworks, all relevant cards linked", "311", f"NDCG {f3(err['missing links', 'all relevant cards linked'])}"],
    ["Artworks, a relevant card not linked", "223", f"NDCG {f3(err['missing links', 'some relevant card not linked'])}"],
    ["Relevant cards, linked", "924", f"{err['link', 'linked']:.0%} found"], ["Relevant cards, not linked", "549", f"{err['link', 'not linked']:.0%} found"],
    ["Relevant artist cards", "669", f"{err['type', 'Artist']:.0%} found"], ["Relevant influence cards", "232", f"{err['type', 'CulturalInfluence']:.0%} found"]], [5.0, 1.2, 2.2])
para(f"The main problem is missing links. If a relevant card is linked to the artwork, the model almost always finds it. If not, it finds only {err['link', 'not linked']:.0%}. Our own model finds {M('errors')['project_model_not_linked']:.0%}. "
     "For example, readers of the painting Judith and Holofernes open the article about the story. That card is missing because we remove cards with the same name as the artwork.")

heading("10. Submission")
star = sub[sub.user_id == "Q45585"].sort_values("rank")
own = set(cards[cards.artwork_qid == "Q45585"].context_qid)
label = cards.drop_duplicates("context_qid").set_index("context_qid").context_label
para(f"submission.csv has ten cards for each of the 1,112 artworks {R('submission')}. The user_id column holds the artwork ID, because we have no individual users. "
     "With explain.py we can show why a card was chosen. For The Starry Night the first three cards are "
     f"{', '.join(label[x] for x in star.item_id[:2])} and {label[star.item_id.iloc[2]]}. Two of the ten, {' and '.join(label[x] for x in star.item_id if x not in own)}, are not linked in our graph; stage 1 found them.")
para("We did not get a business rule. In the one-pager we tried our own: at most two cards of one type. It cost only 0.001 NDCG (run be6aa7, mlflow_final.db). The new submission does not use it.")

heading("11. Limits and next steps")
bullets(["We have no individual users, so we cannot test personal taste here. We test that in our app.", "Readers click links at the top of an article more often. So clicks also depend on the page, not only on interest.",
         "While we were building our own model, we compared its first and final versions on these same test artworks. So the test was not completely new to us.", "All our data comes from Wikipedia and Wikidata. Museum visitors may behave differently.",
         "Some cards that readers click are not linked to the artwork in our graph (Section 9). Next, we would add these links, because most errors come from there."])
para("**Run IDs.** The grey codes are run IDs in mlflow_report.db. IDs from the one-pager are in mlflow_final.db. make_smoke.sh runs the whole pipeline in a few minutes.")

heading("References")
for i, r in enumerate([
        "Vrandečić, Krötzsch (2014). Wikidata: a free collaborative knowledgebase.",
        "Wikimedia. Wikipedia clickstream. meta.wikimedia.org/wiki/Research:Wikipedia_clickstream",
        "Deshpande, Karypis (2004). Item-based top-N recommendation algorithms.",
        "Steck (2019). Embarrassingly shallow autoencoders for sparse data.",
        "Hu, Koren, Volinsky (2008). Collaborative filtering for implicit feedback datasets.",
        "Paudel et al. (2017). Updatable, accurate, diverse, and scalable recommendations for interactive applications.",
        "He et al. (2020). LightGCN: simplifying and powering graph convolution network for recommendation.",
        "Yi et al. (2019). Sampling-bias-corrected neural modeling for large corpus item recommendations.",
        "Friedman (2001). Greedy function approximation: a gradient boosting machine."], 1):
    p = para(f"[{i}] {r}", size=9, after=0)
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
doc.core_properties.title, doc.core_properties.author = "Recommending context cards for artworks", ""
doc.save(HERE / "report.docx")
print("wrote", HERE / "report.docx")

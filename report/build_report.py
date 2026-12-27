"""Builds report.docx, our homework report. Every number comes from runs/ (written by the numbered scripts), with its run ID.

python figures.py && python build_report.py
"""
import json
import re
from pathlib import Path

import numpy as np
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


CITED = []      # keys of REFERENCES in the order of the text; [@key] becomes its number


def number(key):
    if key not in CITED:
        CITED.append(key)
    return f"[{CITED.index(key) + 1}]"


def write(p, text):
    """**bold**, *italic* and [@reference] inside a text."""
    text = re.sub(r"\[@(\w+)\]", lambda m: number(m[1]), text)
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
err_n = pd.read_csv(RUNS / "errors.csv").set_index(["kind", "group"]).n
groups = pd.read_csv(RUNS / "graph_groups.csv").set_index("group")
flag = pd.read_csv(RUNS / "without_spikes.csv").set_index("model")
tuned = {p: pd.read_csv(RUNS / f"tuning_{p}.csv").iloc[0] for p in ("mf", "walk", "knn", "ease", "popular", "lightgcn")}      # best setting first
all_months = pd.read_csv(RUNS / "tuning_popular.csv").query("months == 'all'").ndcg.max()
g, seeds = M("graph_stats"), [M(f"main_seed_{s}") for s in (2026, 2027, 2028)]
mean = lambda k: sum(s[k] for s in seeds) / 3
main, project, walk = res.loc["Main"], res.loc["Project model"], res.loc["RP3beta"]
vs_walk, vs_project = tests.loc["RP3beta"], tests.loc["Project model"]
ci = lambda r: f"[{sign(r.ci_low)}, {sign(r.ci_high)}]"
new = time_.loc["new artworks"]
labels = np.load(HERE.parent / "data" / "reader_click_labels.npz")
n_test, n_tuning, n_clicks = len(labels["test"]), len(labels["tuning"]), labels["clicks_v"].sum()
n_valid = n_tuning // 5
n_click_test = int(err_n["label", "reader clicks"])
seed_runs = ", ".join(J[f"main_seed_{s}"]["run"] for s in (2026, 2027, 2028))

# ================================================================= text
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(1.75)
sec.top_margin, sec.bottom_margin = Cm(1.8), Cm(1.8)
doc.add_paragraph("Recommending context cards for artworks", "Title").alignment = WD_ALIGN_PARAGRAPH.LEFT
para("Homework report, VBA343E Recommender Systems", after=0)
para("Group members: [names]      Date: 27 December 2026 (draft)", after=8)
columns(sec, 1)
columns(doc.add_section(WD_SECTION.CONTINUOUS), 2)

heading("1. What we did")
para("In our project, a visitor looks at an artwork and we show cards that help them understand it: the artist, the movement, the subject, the materials and so on. "
     "In this homework we built a second model for the same task and compared it with our project model (the final model in our app) and with standard baselines. Our models use the texts of the cards. In earlier work on recommending paintings, texts also worked better than image features [@art].")
para("Our main results:")
bullets([f"The new model reaches NDCG@10 = {f3(main.ndcg)}. Our project model reaches {f3(project.ndcg)} and the best baseline {f3(walk.ndcg)}.",
         "The new model is better mainly because it can also find relevant cards that are missing from our graph.",
         f"When Wikidata connects a relevant card to the artwork, the new model shows it {err['link', 'linked']:.0%} of the time."])

heading("2. Data")
para(f"We used the last version of our project data, with 1,112 artworks and {g['cards']:,.0f} cards. There are {g['edges']:,.0f} links between them, which come from Wikidata [@wikidata]. Each card has a short text from Wikipedia.")
para("**Clicks.** Our app does not have enough real users yet, so we used the Wikipedia clickstream [@clickstream]. It is a public file that counts how often readers go from one "
     f"article to another. We counted {n_clicks / 1e6:.1f} million clicks from the article of an artwork to the article of one of our cards, from December 2025 to November 2026. A study found that this data is close to how readers really move through Wikipedia [@readers].")
para("**Who are the users?** The readers are anonymous, so we cannot see what one person clicked. We only know the total for each artwork. So we make one list per artwork, not per person, and our "
     "scores show whether the cards fit the artwork. They do not show whether the cards fit a certain visitor.")
para("**What counts as relevant?** A card is relevant if readers clicked on it, and more clicks mean more relevant. We use log2(1 + clicks), so that very popular cards do not count too much. "
     f"Some artworks have no clicks in the file. For these we used the order of the links in the Wikipedia article. In the test, {n_click_test} artworks have clicks and {n_test - n_click_test} use link order.")

heading("3. How we tested")
para(f"We put {n_test} artworks aside for the test. We trained on {n_tuning - n_valid} others and used {n_valid} to choose settings. After choosing the settings, we trained again on all {n_tuning}.")
para(f"**Why we did not split only by time.** We tried it, and it was too easy. {M('time_repetition')['share_already_clicked']:.0%} of the artwork–card pairs clicked in the last three months had already been clicked before {R('time_repetition')}. "
     f"Just repeating the old clicks gives {f3(time_.loc[('same artworks', 'Repeat earlier clicks')].ndcg)} (run {time_.loc[('same artworks', 'Repeat earlier clicks')].run}). So we test on artworks that the models have not seen clicks for.")
para("**No leakage.** Leakage means that a model sees the test answers during training, which makes its score too good. We avoid this: the clicks of the test artworks are never used in training, and we compute popularity and card-type weights without them. A model should also not learn from future clicks [@leakage]. Our main split does not follow time, so we also check with later months (Section 6).")
para("**Scores.** Each model ranks all possible cards, not a small sample, and we look at the first ten:")
bullets(["**Recall:** how many of the relevant cards are in the list.", "**NDCG:** are the most relevant cards at the top? 1 is a perfect order.", "**MRR:** how early the first relevant card comes.",
         "**Coverage:** the share of all cards that we recommend at least once.", "**Diversity:** how mixed the card types are in a list (entropy)."])
para("We also give 95% confidence intervals (bootstrap). To compare two models we use a paired test on the same artworks (sign-flip test). When we test several things together, we correct the p-values with the Holm method.")

heading("4. Baselines")
para("Baselines are simple or well-known methods that a new model should beat. They can be hard to beat: in a recent comparison, EASE and RP3β did better than the neural models [@simple]. We tuned each one on the 105 validation artworks (Table 1).")
bullets(["**MostPopular / RecentPopular:** the same popular cards for every artwork.", "**ItemKNN** [@itemknn]**:** cards that appear with similar artworks.", "**EASE** [@ease]**:** a linear model that learns which cards go together.",
         "**Matrix factorization** [@mf]**:** gives each artwork and card a vector.", "**RP3β** [@rp3]**:** a random walk between artworks and cards, with less weight on popular cards.",
         "**LightGCN** [@lightgcn]**:** a graph neural network."])
runs_of = lambda *names: ", ".join(J[f"tuning_{n}"]["run"] for n in names)
caption(f"**Table 1.** Chosen settings and validation NDCG@10. Click weight = how much a click counts compared with a link. Runs, from top to bottom: {runs_of('popular', 'knn', 'ease', 'mf', 'lightgcn', 'walk')}.", True)
T = tuned
table(["Method", "Chosen settings", "NDCG"], [
    ["MostPopular", "all months", f3(all_months)], ["RecentPopular", f"last {T['popular'].months} months", f3(T["popular"].ndcg)],
    ["ItemKNN", f"click weight {T['knn'].weight:,.0f}, {T['knn'].k:.0f} neighbours", f3(T["knn"].ndcg)], ["EASE", f"click weight {T['ease'].weight:.0f}, λ = {T['ease'].lam:g}", f3(T["ease"].ndcg)],
    ["Matrix fact.", f"click weight {T['mf'].weight:.0f}, {T['mf'].dim:.0f} factors", f3(T["mf"].ndcg)],
    ["LightGCN", f"click weight {T['lightgcn'].weight:.0f}, {T['lightgcn'].layers:.0f} layers", f3(T["lightgcn"].ndcg)],
    ["RP3β", f"click weight {T['walk'].weight:.0f}, α = {T['walk'].alpha:g}, β = {T['walk'].beta:g}", f3(T["walk"].ndcg)]], [2.3, 4.9, 1.2])
bad, good = res.loc["MF, clicks as yes or no"], res.loc["MF, graded targets"]
para(f"**A mistake we fixed.** In the one-pager, matrix factorization scored only 0.403. We had treated one click and thousands of clicks the same way, which gives {f3(bad.ndcg)} on our current data (run {bad.run}). "
     f"Now more clicks give a higher target, and it scores {f3(good.ndcg)} (run {good.run}).")

heading("5. The models")
heading("Our project model", 2)
para("This is the final model of our project, the one in our app. It takes only the cards linked to the artwork, about 13, and gives each one a score from text similarity (60%) and closeness in the graph (40%). "
     "Cards linked to very many artworks, like oil paint, get a lower score. Card types that readers click more often get a higher one. It also avoids showing many cards of the same type. "
     "If there are fewer than ten cards, RP3β fills the list.")
para("**Why its score is lower here.** Our project report gives 0.919 for the same model. That test uses NDCG@5 and ranks only the cards linked to the artwork. Here a model must choose from all 1,678 cards, and relevant cards that are not linked count as missed. This test is harder, so the two numbers cannot be compared.")
heading("The new model", 2)
para(f"**Stage 1** is a two-tower network [@towers]. One part turns the artwork into a list of 64 numbers and the other part does the same for a card. If the two lists match well, the card gets a high score. "
     f"We keep the best 200 cards. These contain {mean('recall_200'):.0%} of the relevant cards.")
figure("fig1_pipeline", "**Figure 1.** The two stages of the new model.", "Diagram: artwork side and card side go into stage 1, which finds 200 cards; stage 2 ranks them and keeps ten.")
para("**Stage 2** uses 100 small decision trees that are trained one after another (gradient boosting [@boosting]). They predict how many clicks a card gets compared with the most clicked card of that artwork. "
     "They use the score from stage 1, the score of our project model, text, graph, card type and popularity. Trees often work better than deep learning on data in table form [@trees].")
para(f"**Why two stages?** Many large systems first find candidates and then rank them [@retrieval]. Stage 1 is fast and makes sure we do not miss good cards. Stage 2 looks at only 200 cards, so it can use more information.")
para(f"**Cost.** The network has about {seeds[0]['parameters'] / 1000:.0f},000 parameters. Training takes about {mean('train_seconds'):.0f} seconds on one CPU core, and ranking takes less than 1 ms per artwork (runs {seed_runs}).")

heading("6. Results")
names = [("MostPopular", "MostPopular"), ("RecentPopular", "RecentPopular"), ("ItemKNN", "ItemKNN"), ("EASE", "EASE"), ("MF, graded targets", "Matrix fact."),
         ("LightGCN", "LightGCN"), ("RP3beta", "RP3β"), ("Project model", "Project model"), ("Main", "New model")]
names.sort(key=lambda n: res.loc[n[0]].ndcg)
caption(f"**Table 2.** Test results on {n_test} artworks. LightGCN and the new model are averages of three random seeds.", True)
table(["Method", "Recall", "NDCG", "MRR", "Cov.", "Div.", "Run"],
      [[label, f3(r.recall), f3(r.ndcg), f3(r.mrr), f3(r.coverage), f"{r.diversity:.2f}", r.run] for k, label in names for r in [res.loc[k]]],
      [2.4, 1.05, 1.05, 1.0, 0.95, 0.8, 1.2], bold=[8])
figure("fig2_results", "**Figure 2.** NDCG@10 with 95% confidence intervals. Run IDs are in Table 2.", "Dot plot of NDCG at 10 with intervals; the new model is highest.")
para(f"The new model is {vs_walk.difference:.3f} better than RP3β, the best baseline {ci(vs_walk).replace('+', '')} (run {vs_walk.run}). It is {vs_project.difference:.3f} better than our project model {ci(vs_project).replace('+', '')} (run {vs_project.run}). "
     "Both differences are significant (p < 0.001), but the second one is small.")
para(f"Our project model still has an advantage: its lists are more varied ({project.diversity:.2f} against {main.diversity:.2f}), because the new model has no rule for variety. In Section 10 we add one.")
q = new.loc
para(f"**Check with later months.** We also trained on the first nine months and tested new artworks on the last three. The order stayed the same: new model {f3(q['Main'].ndcg)} (run {q['Main'].run}), "
     f"our project model {f3(q['Project model'].ndcg)} (run {q['Project model'].run}), RP3β {f3(q['RP3beta'].ndcg)} (run {q['RP3beta'].run}).")
heading("Our three hypotheses", 2)
para("We wrote these down before the first test. We did not register them with the instructor. For each one we removed a part and measured how much NDCG@10 dropped.")
h = lambda k: tests.loc[k]
caption("**Table 3.** What each part adds to NDCG@10.", True)
table(["Hypothesis", "Adds", "p", "Run"], [[t, sign(h(k).difference), P(h(k).p_holm), h(k).run] for k, t in
      (("H1", "H1: card texts help stage 1"), ("H2", "H2: stage 2 improves the order"), ("H3", "H3: stage 1 score helps stage 2"))], [4.9, 1.1, 1.2, 1.2])
para(f"All three are supported, but only H2 is a big effect. Without stage 2 the score is only {f3(res.loc['H2'].ndcg)}. H1 and H3 are real but very small. "
     "So stage 1 is useful for finding cards, and stage 2 does the real ranking.")

heading("7. Graph experiments")
para(f"**What the graph looks like** {R('graph_stats')}. Artworks and cards are the points, and links connect them. An artwork has about 13 cards. Half of the cards belong to only one artwork, but oil paint is linked to {g['card_degree_max']:,.0f}. "
     f"The graph has {g['components']:.0f} separate parts, and almost everything is in the biggest one. We found {g['communities']:.0f} communities, which are groups with many links inside. "
     f"The most connected core has {g['nodes_in_max_core']:.0f} points, each with at least {g['max_core']:.0f} links to the others.")
figure("fig3_graph", f"**Figure 3.** NDCG@10 of LightGCN with more layers {R('graph_depth')}, and of four models for artworks with few or many cards {R('graph_groups')}. The two vertical axes are different.",
       "Two line charts: LightGCN score by number of layers, and scores of four models by number of linked cards.")
d = M("graph_depth")
small, large = groups.iloc[0], groups.iloc[2]
para(f"**When do more layers hurt?** LightGCN is best with 3 layers ({f3(d['layers_3'])}), about the same with 4 ({f3(d['layers_4'])}) and worse with 6 ({f3(d['layers_6'])}). We think that with many layers all artworks start to look the same, because they share cards like oil paint. This is called over-smoothing. Other graph recommenders also work best with only a few layers [@layers].")
para(f"**Which artworks gain?** LightGCN needs many links: it scores {f3(small.LightGCN)} for artworks with 4–10 cards and {f3(large.LightGCN)} for artworks with 15–25. For RP3β we see no clear gain over ItemKNN in any group: all three confidence intervals include zero.")
fr, fl, sp = flag.loc["RP3beta"], flag.loc["LightGCN"], M("click_spikes")
para(f"**Without the strange artworks.** {sp['artworks']:.0f} artworks have a sudden jump in clicks (Section 8). We left them out of the training and tested on the other {M('spikes_RP3beta')['tested']:.0f} test artworks. RP3β stays at {f3(fr.without_spikes)} "
     f"(p = {fr.p:.2f}, run {fr.run}) and LightGCN goes from {f3(fl.all_artworks)} to {f3(fl.without_spikes)} (p = {fl.p:.2f}, run {fl.run}). These changes are too small to count as real.")

heading("8. Checking our data")
para("We did not get a changed copy of our data from the instructor, so we could not search for planted changes. Instead, we did two things: we looked for strange patterns in our own data, and we tested our checks with errors that we planted ourselves.")
jump = pd.read_csv(RUNS / "click_spikes.csv").set_index("artwork").loc["Beauty Revealed"]
bullets([f"**What we looked for:** artworks with a sudden jump in clicks. We call it a jump if the best month has at least five times the clicks of a usual month, and at least 100 clicks.",
         f"**What we found:** {sp['artworks']:.0f} of the 1,112 artworks {R('click_spikes')}. For example, Beauty Revealed usually has about {jump.usual_month:.0f} clicks a month, but it had {jump.clicks:,} in October 2026. The IDs are in runs/click_spikes.csv.",
         "**Why it happens:** we do not know. The file has only monthly totals, so we cannot see who clicked or why.",
         f"**Does it matter?** Only a little. These artworks have {sp['share_of_clicks']:.0%} of all clicks. For {sp['compared']:.0f} of them in the test, we replaced the jump with a usual month. The NDCG of the new model went from {f3(sp['ndcg_real_clicks'])} to {f3(sp['ndcg_usual_month'])}.",
         "**What we did:** we kept them, because we have no proof that these clicks are wrong."])

pe = pd.read_csv(RUNS / "planted_errors.csv").set_index("kind")
heading("A test with errors we planted ourselves", 2)
para(f"We made a copy of our data and put errors in it, in five rounds {R('planted_errors')}. The real data did not change. We wrote the checks before we ran the test and did not change them afterwards. "
     "A false alarm is when a check reports a mistake in a place where we did not plant one. We did not count what the checks already reported before we planted anything.")
caption("**Table 4.** Errors we planted and errors our checks found.", True)
what = [("click jump", "Click jump in one month"), ("double card", "Same card with two IDs"), ("wrong type", "Card with a wrong type"), ("wrong link", "Card linked to a wrong artwork"), ("copied artwork", "Artwork copied")]
table(["Error", "Planted", "Found", "False alarms"], [[t, f"{pe.planted[k]}", f"{pe.found[k]} ({pe.share_found[k]:.0%})", f"{pe.new_false_alarms[k]}"] for k, t in what], [3.7, 1.35, 1.75, 1.6])
para("Our checks are good at big and clear errors. They found every click jump of ten times or more, and every double card with the same name. They missed most small jumps, wrong types and wrong links. "
     "One wrong card among 14,015 links looks almost normal, so a person would have to check it.")
para(f"In our real data, the double-card check also marks {pe.flagged_before['double card']} cards. Some are true doubles, such as two IDs for surrealism. Others only share a name, such as George Washington (the person and a painting).")

heading("9. Which relevant cards are not shown")
N = lambda kind, group: f"{err_n[kind, group]:,}"
para("Some cards that readers clicked are not in our list of ten. Part of this comes from a choice we made on purpose: we link a card to an artwork only if our sources, mainly Wikidata, support the link. Here we show which cards and artworks this affects.")
caption(f"**Table 5.** Relevant cards that Wikidata connects to the artwork, and how many of them are in the ten cards of the new model {R('errors')}.", True)
kinds = [("Artist", "Artist"), ("MainSubject", "Main subject"), ("HistoricalContext", "Historical context"), ("ArtMovement", "Art movement"), ("Genre", "Genre"),
         ("CulturalInfluence", "Influence"), ("MaterialTechnique", "Material and technique")]
table(["Card type", "Relevant cards", "In our ten"], [[label, N("linked type", k), f"{err['linked type', k]:.0%}"] for k, label in kinds], [4.0, 2.4, 2.0])
e = M("errors")
para(f"**By card type.** The model shows almost all artists and main subjects. Influences change from artwork to artwork: {e['influence_artworks']:.0f} artworks have relevant influence cards, and the model shows all of them for {e['influence_all_found']:.0f} and none for {e['influence_none_found']:.0f}. "
     "The last three types have few cards, so their percentages are less certain.")
few, many = [k for k in err["readers"].index if k.startswith("up to")][0], [k for k in err["readers"].index if k.startswith("over")][0]
para(f"**By artwork.** Artworks with many clicks are harder. Their NDCG is {f3(err['readers', many])}, and for artworks with fewer clicks it is {f3(err['readers', few])}.")
para(f"**What we could get from Wikidata.** {N('link', 'not linked')} other relevant cards are not connected to the artwork in our Wikidata data, and the model shows only {err['link', 'not linked']:.0%} of them. This follows from our choice: we prefer links with a source to guessed links. It costs little, because "
     f"these cards get only {e['clicks_not_linked']:.0%} of the clicks on relevant cards.")

heading("10. Our two-card rule")
rt = pd.read_csv(RUNS / "card_rule.csv")
rule = {k: rt[rt.split == k].set_index("limit") for k in ("validation", "test")}
v2, t2, t0 = rule["validation"].loc[2], rule["test"].loc[2], rule["test"].loc[0]
own_rule = res.loc["Project model, two per type"]
para("We did not get a business constraint, so we use our own rule: **a list can have at most two cards of one type.**")
para(f"**Why we chose it.** In an early test of our app, one user got five influence cards in a list of ten. Influences are our largest type ({(cards.relation_type == 'CulturalInfluence').mean():.0%} of all links), so they can easily fill a list. "
     "A visitor should also see other sides of an artwork, such as its movement, its subject or its material.")
para("**How it works.** We go down the ranking of the new model and skip a card if the list already has two cards of its type. We do this after stage 2, so nothing is trained again. Re-ranking a finished list is a common way to add variety [@diversity]. A recent news recommender also uses fixed rules for the mix of a list [@news].")
para(f"**How we chose the number two.** We tried eight limits, from two to nine cards, on the validation artworks. Before we looked, we decided to take the strictest limit that costs less than 5% of the NDCG, even at the bad end of its confidence interval. "
     f"All eight passed, so we took two. It costs {-v2.change:.3f} there (run {v2.run}).")
figure("fig4_rule", f"**Figure 4.** The new model with eight limits and without a limit (white points). Left: NDCG@10. Right: how many of the seven card types are in a list. Runs from {v2.run} to {t0.run} are in runs/card_rule.csv.",
       "Two line charts by limit per type: accuracy falls slightly at a limit of two, variety rises.")
para(f"**What we lose and gain on the test artworks.** NDCG goes from {f3(t0.ndcg)} (run {t0.run}) to {f3(t2.ndcg)} (run {t2.run}). This loss is small but real (p < 0.001). A list now shows {t2.types:.1f} card types instead of {t0.types:.1f}, "
     f"and the diversity goes from {t0.diversity:.2f} to {t2.diversity:.2f}. Without the rule, only {t0.obey_2:.0%} of the lists follow it. Our project model has {f3(own_rule.ndcg)} with the same rule (run {own_rule.run}).")

heading("11. Submission")
sb = J["submission"]
para(f"submission.csv has ten cards for each of the 1,112 artworks and follows the two-card rule {R('submission')}. The user_id column holds the artwork ID, because we have no individual users.")
star = sub[sub.user_id == "Q45585"].sort_values("rank")
own = set(cards[cards.artwork_qid == "Q45585"].context_qid)
label = cards.drop_duplicates("context_qid").set_index("context_qid").context_label
extra = [label[x] for x in star.item_id if x not in own]
count = {1: "One", 2: "Two", 3: "Three", 4: "Four"}[len(extra)]
para(f"With explain.py we can show why a card was chosen. For The Starry Night the first three cards are {label[star.item_id.iloc[0]]}, {label[star.item_id.iloc[1]]} and {label[star.item_id.iloc[2]]}. "
     f"The rule also has a cost here: ukiyo-e is left out, because two other influence cards have a higher score. {count} of the ten ({', '.join(extra)}) are not linked to the painting in our graph; stage 1 found them, and their scores are very low.")

heading("12. Limits and next steps")
bullets(["We have no individual users, so we cannot test personal taste here. We test that in our app.", "Readers click links at the top of an article more often. So clicks also depend on the page, not only on interest.",
         "While we were building our project model, we compared its first and final versions on these same test artworks. We also corrected some subject cards after a first test of the new model, and then ran everything again. So the test was not completely new to us.", "All our data comes from Wikipedia and Wikidata. Museum visitors may behave differently.",
         "Our cards depend on what Wikidata lists (Section 9). Next, we would add other sources, for example for influences."])
para("**Run IDs.** The grey codes are run IDs in mlflow_report.db. make_smoke.sh runs the whole pipeline in a few minutes.")

heading("References")
def link(p, address, size):
    """Clickable web address."""
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), p.part.relate_to("https://" + address, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True))
    r = p.add_run(address)
    r.font.size, r.font.color.rgb = Pt(size), RGBColor(0x1F, 0x5F, 0xA8)
    h.append(r._r)
    p._p.append(h)


REFERENCES = {
    "wikidata": ("Vrandečić, Krötzsch (2014). Wikidata: a free collaborative knowledgebase. Communications of the ACM 57(10).", "doi.org/10.1145/2629489"),
    "clickstream": ("Wikimedia. Research: Wikipedia clickstream.", "meta.wikimedia.org/wiki/Research:Wikipedia_clickstream"),
    "itemknn": ("Deshpande, Karypis (2004). Item-based top-N recommendation algorithms. ACM Transactions on Information Systems 22(1).", "doi.org/10.1145/963770.963776"),
    "ease": ("Steck (2019). Embarrassingly shallow autoencoders for sparse data. WWW 2019.", "doi.org/10.1145/3308558.3313710"),
    "mf": ("Hu, Koren, Volinsky (2008). Collaborative filtering for implicit feedback datasets. ICDM 2008.", "doi.org/10.1109/ICDM.2008.22"),
    "rp3": ("Paudel et al. (2017). Updatable, accurate, diverse, and scalable recommendations for interactive applications. ACM Transactions on Interactive Intelligent Systems 7(1).", "doi.org/10.1145/2955101"),
    "lightgcn": ("He et al. (2020). LightGCN: simplifying and powering graph convolution network for recommendation. SIGIR 2020.", "doi.org/10.1145/3397271.3401063"),
    "towers": ("Yi et al. (2019). Sampling-bias-corrected neural modeling for large corpus item recommendations. RecSys 2019.", "doi.org/10.1145/3298689.3346996"),
    "boosting": ("Friedman (2001). Greedy function approximation: a gradient boosting machine. Annals of Statistics 29(5).", "doi.org/10.1214/aos/1013203451"),
    "art": ("Yilma, Leiva (2023). The elements of visual art recommendation: learning latent semantic representations of paintings. CHI 2023.", "doi.org/10.1145/3544548.3581477"),
    "readers": ("Arora et al. (2022). Wikipedia reader navigation: when synthetic data is enough. WSDM 2022.", "doi.org/10.1145/3488560.3498496"),
    "leakage": ("Ji et al. (2023). A critical study on data leakage in recommender system offline evaluation. ACM Transactions on Information Systems.", "doi.org/10.1145/3569930"),
    "simple": ("Anelli et al. (2022). Top-N recommendation algorithms: a quest for the state-of-the-art. UMAP 2022.", "doi.org/10.1145/3503252.3531292"),
    "retrieval": ("Huang et al. (2024). A comprehensive survey on retrieval methods in recommender systems. arXiv.", "arxiv.org/abs/2407.21022"),
    "trees": ("Grinsztajn, Oyallon, Varoquaux (2022). Why do tree-based models still outperform deep learning on typical tabular data? NeurIPS 2022.", "arxiv.org/abs/2207.08815"),
    "layers": ("Zhou et al. (2023). Layer-refined graph convolutional networks for recommendation. ICDE 2023.", "arxiv.org/abs/2207.11088"),
    "diversity": ("Wu et al. (2024). Result diversification in search and recommendation: a survey. IEEE Transactions on Knowledge and Data Engineering 36(10).", "doi.org/10.1109/TKDE.2024.3382262"),
    "news": ("Li et al. (2025). D-RDW: diversity-driven random walks for news recommender systems. RecSys 2025.", "doi.org/10.1145/3705328.3748016"),
}
assert set(CITED) == set(REFERENCES)
for key in CITED:
    p = para(f"{number(key)} {REFERENCES[key][0]} ", size=9, after=0)
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.7), Cm(-0.7)
    link(p, REFERENCES[key][1], 9)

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

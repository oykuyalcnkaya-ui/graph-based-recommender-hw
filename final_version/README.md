# Week 12 one-pager on the final project version

Person = anonymous Wikipedia reader (1,798,197 clicks); query and evaluation unit = artwork (1,112); item = context card (1,526); 13,686 artwork-card pairs in the graph. No ArtEmis. user_id in submission.csv holds the artwork QID.
Relevance = project's COMBINED label over the whole catalogue: Wikipedia reader clicks, Dec 2025 - Nov 2026, or article link order when an artwork has no clicks.
Split = the project's own held-out artworks (534 test, 526 tuning; baselines use 421 train / 105 validation).
Every method ranks the full catalogue. Listing the artwork's own cards first was tuned per baseline; all baselines chose it.

Run in a folder that holds copies of final/, ablation/, clickstream/, survey/six/ and the card file as cards.csv:
labels.py, tune3.py <models>, tune3b.py a|b|c|d, test3.py, fixsub.py, fill_form_final.py <blank> <out>, explain_final.py --user <artwork QID>.

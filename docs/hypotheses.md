# Hypotheses for the main model

Written on 26 December 2026, after tuning on the validation artworks and before the new model was scored on the test
artworks. No checkpoint or business constraint was issued to us, so these are our own and were not registered with the
instructor. The test artworks are the project's fixed held-out half; earlier models of the project were already scored
on them, so they are unseen by this model but not by us.

Metric: NDCG@10 on the 534 test artworks, paired by artwork, mean of three seeds, sign-flip test, Holm correction over
the three hypotheses, alpha 0.05.

| | Hypothesis | Ablation | Supported if |
|---|---|---|---|
| H1 | Card text helps the two-tower network | Train the towers without text, then the same second stage | the full model is higher, p < 0.05 |
| H2 | Re-ranking improves the order of the 200 candidates | Keep the ten best cards of the two-tower network | the full model is higher, p < 0.05 |
| H3 | The two-tower score helps the re-ranker | Train the second stage without that feature | the full model is higher, p < 0.05 |

Planned comparisons outside the family: main model against the best baseline, and against the project's final model
that we submitted on 23 December.

Added later on 26 December: after the first test we corrected the main subject cards in our data (some were missing) and
repeated the tuning, the training and the test with the same three hypotheses and the same model settings. The report gives
the results of the repeated test. The two halves stayed the same, apart from three artworks that got a label and one that lost it.

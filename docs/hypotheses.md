# Hypotheses to register at CP1

Draft. Register them before looking at test results on the issued copy, and don't edit them afterwards.
Metric: NDCG@10 on the test window, paired by user, averaged over 3 seeds, sign-flip test, Holm-corrected, alpha 0.05.

| | Hypothesis | Ablation | Supported if |
|---|---|---|---|
| H1 | Re-ranking the 200 candidates with a sequence model beats the retrieval and popularity order alone | Remove gSASRec from stage 2 | Full model is higher, p < 0.05 |
| H2 | The order of a user's edits carries signal, not only the set of articles | Train and score gSASRec on shuffled histories | Full model is higher, p < 0.05 |
| H3 | Many negatives with the calibrated gBCE loss beat the original SASRec loss in a small catalogue | One negative with BCE | Full model is higher, p < 0.05 |

A hypothesis that fails is still a result. Report it with its interval.

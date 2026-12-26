# Hypotheses for the one-pager, written before the test split was scored

Main model: EASE keeps 200 candidates, then a weighted sum of four signals ranks them to 10
(NeuMF, EASE, a three-step random walk, MiniLM text similarity). Weights were set on validation.

- H1: NeuMF adds signal. Remove it and NDCG@10 falls.
- H2: The random walk adds signal. Remove it and NDCG@10 falls.
- H3: Card text adds signal. Remove it and NDCG@10 falls.

Test: paired by user, mean of 3 seeds, sign-flip test, Holm-corrected, alpha 0.05.

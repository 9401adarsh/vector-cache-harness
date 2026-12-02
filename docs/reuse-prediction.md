# Reuse prediction

The model predicts whether an accessed partition will be accessed again within the next 100 query events. For query 200, the label covers queries 201–300. Future accesses create offline labels only; online features use the current query and completed history.

The report comparison fits two L2-regularized logistic models:

| Model | Inputs |
|---|---|
| History8 | Unseen flag, recency, total frequency, previous 10/100/1,000-query counts, partition bytes, modeled fetch cost |
| Geometry12 | History8 plus current normalized probe rank, current relative centroid distance, and previous-four-access means of both |

Historical summaries exclude the current query. The means cover accesses to the same partition, not the last four queries. Training-only scaling is reused for validation. Each model chooses C from 0.01/0.1/1 by validation AP. Final test stays unused.

Follow [the runnable workflow](running-experiments.md) to create a training config with `extended_feature_count: 12`. Passing this explicitly avoids selecting legacy fifteen-feature behavior in older configs.

The training command exports causal features, checks them against independent Python calculations, creates labels separately, fits models, and checks native probabilities against Python within 1e-9. Split tails without a full future window are excluded. Configured profile length determines the unseen-recency sentinel; future trace length does not.

Outputs include `report.md`, per-family `history-model.json` and `history_ivf-model.json`, `prediction-report.json`, separate feature/label CSVs and diagnostic plots. AP is reuse ranking quality, not Recall@10; inspect positive-label prevalence, Brier score and calibration alongside it. Bootstrap intervals remain exploratory.

Models feed the implemented [learned cache policies](learned-caching.md). Squared L2 and cosine are supported. Prediction gains do not establish better retention: measure fetched bytes under the same total memory budget.

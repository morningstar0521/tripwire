# Cost-threshold sensitivity

**ASSUMPTION: illustrative costs, not from a real business.** Same model and calibrated scores, test window (latest 7.5% by TransactionDT) (44,290 transactions, 1,733 fraud). C_fn = 1 (the missed fraud amount is lost); C_review = fixed cost of one manual review in TransactionAmt units. Nothing here was tuned on test: the costs are a business choice, and the model's own threshold stays at the assumed C_review = 5.

Cost = missed fraud amount x C_fn + reviews x C_review. "vs review none / all" = cost relative to never reviewing and to reviewing every transaction (lower is better, 100% = same cost).

| C_review | Review rate | Precision | Recall | Fraud amount caught | Cost vs review none | Cost vs review all |
|---|---|---|---|---|---|---|
| 1 | 37.9% | 9.0% | 87.1% | 96.3% | 9.8% | 61.5% |
| 2 | 23.8% | 13.1% | 79.5% | 92.2% | 15.3% | 48.3% |
| 5 (current) | 12.7% | 21.6% | 70.0% | 86.8% | 23.3% | 29.3% |
| 10 | 7.8% | 31.0% | 61.4% | 78.7% | 33.6% | 21.2% |
| 20 | 4.8% | 43.9% | 54.0% | 71.3% | 44.0% | 13.9% |
| 50 | 2.8% | 59.2% | 42.6% | 57.7% | 64.7% | 8.2% |

Reading it: cheaper reviews (top rows) mean more reviews, higher recall and lower precision; dearer reviews make the rule flag only high-probability or high-amount transactions. A cost above 100% of "review none" means the rule loses to doing nothing at that price: a sign the calibrated probabilities are off for this window (see the reliability diagram).

# Label delay: when does the recall rule fire?

**SIMULATION** on the test window (44,290 transactions, 1,733 fraud, 16.1 days of transaction time) with the champion's real review decisions. Label delays are drawn from assumed scenarios, not measured. The rule is the live one (`monitoring.trigger.evaluate_recall`): last 5,000 matured decisions, at least 50 matured fraud labels, recall at the cost threshold vs val 0.755, fires at a 5% relative drop. Evaluated every 6 hours of simulated time; random scenarios run 5 seeds (median, range in brackets). Days are counted from the first test transaction.

| Scenario | Delay for fraud labels | Fraud labels matured by the end of traffic | Rule can first evaluate (day) | Rule first fires (day) | Extra delay vs immediate (days) |
|---|---|---|---|---|---|
| immediate | none | 100% | 0.5 | 0.5 | n/a |
| fixed_7d | 7 days | 57% | 7.5 | 7.5 | 7.0 |
| chargeback | lognormal, median 30 d | 2% | 17.0 (16.8 to 17.5) | 17.2 (16.8 to 21.5) | 16.8 (16.2 to 21.0) |
| mixed | 30% fast (mean 2 d) + 70% chargeback | 28% | 3.0 (2.8 to 3.8) | 3.0 (2.8 to 4.2) | 2.5 (2.2 to 3.8) |

Reading it: with immediate labels the rule fires as soon as it has enough fraud labels and the drop is visible. With realistic delays most fraud labels arrive after the traffic they describe, so the same decay is detected weeks later. Ways to shorten that: proxy labels that arrive early (fraud reports, issuer alerts, rule hits), input-drift monitoring that needs no labels (PSI), and a smaller minimum-positives setting at the cost of noisier decisions.

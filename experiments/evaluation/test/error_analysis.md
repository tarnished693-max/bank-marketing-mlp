# Error analysis

- Errors at threshold 0.50: **1195 FP**, **289 FN** -> most common confusion: false positives (predicted subscribe, did not).
- Proposed fix: decision threshold tuned on the validation set (thr = 0.726) -> errors become **403 FP**, **428 FN**.
- Failure categories and `failure_cases.csv` below use the tuned (deployed) threshold.

| Metric | thr = 0.50 | tuned |
|---|---|---|
| precision_yes | 0.297 | 0.475 |
| recall_yes | 0.636 | 0.460 |
| f1_yes | 0.404 | 0.468 |
| macro_f1 | 0.635 | 0.699 |
| accuracy | 0.781 | 0.877 |

## Failure categories (all errors at tuned threshold)

| Type | Category | Count |
|---|---|---|
| FN | Other | 212 |
| FP | Confident error | 200 |
| FP | Borderline | 153 |
| FN | Low-information record (contact unknown) | 59 |
| FN | Borderline | 58 |
| FN | Atypical segment (student/retired/60+) | 45 |
| FN | Prior-campaign outcome misleading | 32 |
| FP | Other | 32 |
| FN | Confident error | 22 |
| FP | Atypical segment (student/retired/60+) | 15 |
| FP | Prior-campaign outcome misleading | 2 |
| FP | Low-information record (contact unknown) | 1 |

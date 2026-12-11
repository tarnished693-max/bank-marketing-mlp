# Week 12 - validation error report

All numbers are on the VALIDATION split; the test split is untouched.

## Most common confusion per model (val-tuned threshold)

| Model | Threshold | FP | FN | Dominant error | Share |
|---|---|---|---|---|---|
| Trivial Baseline | 0.5 | 0 | 794 | false_negative | 100% |
| Logistic Regression | 0.6734 | 348 | 459 | false_negative | 57% |
| Model A (Shallow MLP) | 0.6376 | 472 | 380 | false_positive | 55% |
| Model B (Deeper MLP) | 0.6563 | 419 | 399 | false_positive | 51% |
| Model C (Tuned MLP) | 0.6558 | 457 | 391 | false_positive | 54% |
| Final candidate (Model A, seed 7) | 0.7257 | 384 | 416 | false_negative | 52% |

## Proposed fix: re-tune the decision threshold (validation only)

Class-weighted training pushes probabilities up, so the default 0.50 cut-off is not the operating point the client wants. Rows below show the trade-off.

**Logistic Regression**

| Strategy | Thr | Precision | Recall | F1 | FP | FN | 5:1 cost |
|---|---|---|---|---|---|---|---|
| default 0.50 | 0.5 | 0.2686 | 0.6398 | 0.3784 | 1383 | 286 | 2813 |
| max-F1 (val) | 0.6734 | 0.4905 | 0.4219 | 0.4536 | 348 | 459 | 2643 |
| max-F2 (val, recall-weighted) | 0.4768 | 0.2494 | 0.694 | 0.367 | 1658 | 243 | 2873 |
| min-cost 5:1 FN:FP (val) | 0.554 | 0.3386 | 0.5642 | 0.4232 | 875 | 346 | 2605 |

**Model A (Shallow MLP)**

| Strategy | Thr | Precision | Recall | F1 | FP | FN | 5:1 cost |
|---|---|---|---|---|---|---|---|
| default 0.50 | 0.5 | 0.337 | 0.6171 | 0.4359 | 964 | 304 | 2484 |
| max-F1 (val) | 0.6376 | 0.4673 | 0.5214 | 0.4929 | 472 | 380 | 2372 |
| max-F2 (val, recall-weighted) | 0.4608 | 0.3034 | 0.6587 | 0.4154 | 1201 | 271 | 2556 |
| min-cost 5:1 FN:FP (val) | 0.6149 | 0.4516 | 0.5403 | 0.492 | 521 | 365 | 2346 |

**Model B (Deeper MLP)**

| Strategy | Thr | Precision | Recall | F1 | FP | FN | 5:1 cost |
|---|---|---|---|---|---|---|---|
| default 0.50 | 0.5 | 0.3476 | 0.6234 | 0.4463 | 929 | 299 | 2424 |
| max-F1 (val) | 0.6563 | 0.4853 | 0.4975 | 0.4913 | 419 | 399 | 2414 |
| max-F2 (val, recall-weighted) | 0.4933 | 0.3457 | 0.6348 | 0.4476 | 954 | 290 | 2404 |
| min-cost 5:1 FN:FP (val) | 0.5609 | 0.3998 | 0.5806 | 0.4735 | 692 | 333 | 2357 |

**Model C (Tuned MLP)**

| Strategy | Thr | Precision | Recall | F1 | FP | FN | 5:1 cost |
|---|---|---|---|---|---|---|---|
| default 0.50 | 0.5 | 0.3292 | 0.636 | 0.4338 | 1029 | 289 | 2474 |
| max-F1 (val) | 0.6558 | 0.4686 | 0.5076 | 0.4873 | 457 | 391 | 2412 |
| max-F2 (val, recall-weighted) | 0.5421 | 0.3726 | 0.6096 | 0.4625 | 815 | 310 | 2365 |
| min-cost 5:1 FN:FP (val) | 0.5734 | 0.4007 | 0.5819 | 0.4746 | 691 | 332 | 2351 |

**Final candidate (Model A, seed 7)**

| Strategy | Thr | Precision | Recall | F1 | FP | FN | 5:1 cost |
|---|---|---|---|---|---|---|---|
| default 0.50 | 0.5 | 0.2975 | 0.6625 | 0.4106 | 1242 | 268 | 2582 |
| max-F1 (val) | 0.7257 | 0.4961 | 0.4761 | 0.4859 | 384 | 416 | 2464 |
| max-F2 (val, recall-weighted) | 0.4913 | 0.2925 | 0.6801 | 0.4091 | 1306 | 254 | 2576 |
| min-cost 5:1 FN:FP (val) | 0.6439 | 0.436 | 0.5403 | 0.4826 | 555 | 365 | 2380 |

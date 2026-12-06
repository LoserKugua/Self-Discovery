# POD_FAILURE evidence dry-run

### files

- `dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/aiops2022_trace_evidence_sample_1000_test.jsonl`
- `dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/aiops2022_trace_evidence_sample_2000_train.jsonl`

### test

`exact` = the label's own pod/node has a direct series (real evidence).
`replica` = only a sibling pod of the same service does (ambiguous, not evidence).

| type | windows | exact series | replica-only | has_signal | injections |
|---|---|---|---|---|---|
| CPU | 29 | 14 (48%) | 15 | 12 | 8 |
| DISK | 28 | 0 (0%) | 0 | 0 | 12 |
| MEMORY | 29 | 24 (83%) | 5 | 12 | 6 |
| NETWORK | 29 | 15 (52%) | 14 | 6 | 20 |
| **total** | **115** | **53** | **34** | **30** | **46** |

### train

`exact` = the label's own pod/node has a direct series (real evidence).
`replica` = only a sibling pod of the same service does (ambiguous, not evidence).

| type | windows | exact series | replica-only | has_signal | injections |
|---|---|---|---|---|---|
| CPU | 200 | 150 (75%) | 50 | 112 | 18 |
| DISK | 200 | 67 (34%) | 0 | 55 | 30 |
| MEMORY | 200 | 80 (40%) | 120 | 42 | 14 |
| NETWORK | 200 | 70 (35%) | 130 | 24 | 47 |
| **total** | **800** | **367** | **300** | **233** | **109** |

## verdict

- train: no POD_FAILURE windows
- test: no POD_FAILURE windows

# POD_FAILURE evidence dry-run

### files

- `dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/aiops2022_trace_evidence_consistency_candidates.jsonl`
- `dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/aiops2022_trace_evidence_sample_1000_test.jsonl`
- `dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/aiops2022_trace_evidence_sample_2000_train.jsonl`

### aiops2022_trace_evidence_consistency_candidates

`exact` = the label's own pod/node has a direct series (real evidence).
`replica` = only a sibling pod of the same service does (ambiguous, not evidence).

| type | windows | exact series | replica-only | has_signal | injections |
|---|---|---|---|---|---|
| CPU | 1374 | 0 (0%) | 0 | 0 | 18 |
| DISK | 1368 | 0 (0%) | 0 | 0 | 30 |
| MEMORY | 1374 | 0 (0%) | 0 | 0 | 17 |
| NETWORK | 1374 | 0 (0%) | 0 | 0 | 61 |
| POD_FAILURE | 3648 | 0 (0%) | 0 | 0 | 10 |
| **total** | **9138** | **0** | **0** | **0** | **136** |

### test

`exact` = the label's own pod/node has a direct series (real evidence).
`replica` = only a sibling pod of the same service does (ambiguous, not evidence).

| type | windows | exact series | replica-only | has_signal | injections |
|---|---|---|---|---|---|
| CPU | 29 | 14 (48%) | 15 | 12 | 8 |
| DISK | 28 | 0 (0%) | 0 | 0 | 12 |
| MEMORY | 29 | 24 (83%) | 5 | 12 | 6 |
| NETWORK | 29 | 15 (52%) | 14 | 6 | 20 |
| POD_FAILURE | 28 | 28 (100%) | 0 | 24 | 4 |
| **total** | **143** | **81** | **34** | **54** | **50** |

### train

`exact` = the label's own pod/node has a direct series (real evidence).
`replica` = only a sibling pod of the same service does (ambiguous, not evidence).

| type | windows | exact series | replica-only | has_signal | injections |
|---|---|---|---|---|---|
| CPU | 200 | 150 (75%) | 50 | 112 | 18 |
| DISK | 200 | 67 (34%) | 0 | 55 | 30 |
| MEMORY | 200 | 80 (40%) | 120 | 42 | 14 |
| NETWORK | 200 | 70 (35%) | 130 | 24 | 47 |
| POD_FAILURE | 200 | 33 (16%) | 167 | 16 | 6 |
| **total** | **1000** | **400** | **467** | **249** | **115** |

### aiops2022_trace_evidence_consistency_candidates

#### POD_FAILURE detail

| outcome | windows |
|---|---|
| entity absent from Metrics block | 3648 |

target entity level: service=2230, pod=1418

independent injections: **10** (date x failure_type x entity)

### test

#### POD_FAILURE detail

| outcome | windows |
|---|---|
| usable (own series with a move) | 24 |
| own series present but flat at window minute | 4 |

target entity level: pod=28

signature direction among usable windows: up=20 down=5 (ratio median 1.03)
- **most usable POD_FAILURE windows show activity RISING, not collapsing.** That contradicts a process termination and explains the POD_FAILURE -> CPU/MEMORY confusion.

independent injections: **4** (date x failure_type x entity)

### train

#### POD_FAILURE detail

| outcome | windows |
|---|---|
| only replicas shown, label entity has no own series (median 15 replicas visible) | 59 |
| only replicas shown, label entity has no own series (median 1 replicas visible) | 34 |
| only replicas shown, label entity has no own series (median 8 replicas visible) | 33 |
| only replicas shown, label entity has no own series (median 2 replicas visible) | 33 |
| own series present but flat at window minute | 17 |
| usable (own series with a move) | 16 |
| only replicas shown, label entity has no own series (median 5 replicas visible) | 8 |

target entity level: service=167, pod=33

signature direction among usable windows: up=16 down=0 (ratio median 1.13)
- **most usable POD_FAILURE windows show activity RISING, not collapsing.** That contradicts a process termination and explains the POD_FAILURE -> CPU/MEMORY confusion.

independent injections: **6** (date x failure_type x entity)

## verdict

- train: POD_FAILURE 200 windows -> 33 with a direct series -> 16 with a move
- test: POD_FAILURE 28 windows -> 28 with a direct series -> 24 with a move

- **filter alone will NOT fix POD_FAILURE**: 33 usable training windows < 100.
  Filtering removes the unlearnable windows but leaves too few to train on,
  so the class should be dropped (5 types -> 4) OR the evidence extraction
  must be changed to pull pod-scoped series / k8s lifecycle events for POD_FAILURE windows.
- usable training injections = 1 < 10: even the remaining windows are repeats of a handful of faults.
- usable training windows span dates: ['2022-05-01']


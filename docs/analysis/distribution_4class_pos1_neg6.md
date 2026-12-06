# Sampled context-evidence distribution report

## train split

source: `dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/aiops2022_trace_evidence_sample_2000_train.jsonl`

**train**: 1800 windows = 800 positive + 1000 negative (positive rate 44.4%)

#### class balance

| anomaly_type | n | share of all | share of positives |
|---|---|---|---|
| NO_ANOMALY | 1000 | 55.6% | - |
| CPU | 200 | 11.1% | 25.0% |
| DISK | 200 | 11.1% | 25.0% |
| NETWORK | 200 | 11.1% | 25.0% |
| MEMORY | 200 | 11.1% | 25.0% |

#### date coverage

| date | positive | negative |
|---|---|---|
| 2022-05-01 | 164 | 1000 |
| 2022-05-03 | 169 | 0 |
| 2022-05-05 | 84 | 0 |
| 2022-05-07 | 184 | 0 |
| 2022-05-09 | 199 | 0 |

- dates with positives but no negatives: ['2022-05-03', '2022-05-05', '2022-05-07', '2022-05-09']

#### independent fault injections (date x failure_type x entity)

| anomaly_type | injections | windows | windows/injection (max) |
|---|---|---|---|
| CPU | 18 | 200 | 20 |
| DISK | 30 | 200 | 14 |
| MEMORY | 14 | 200 | 30 |
| NETWORK | 47 | 200 | 12 |
| **total** | **109** | **800** | |

- 800 positive windows collapse into 109 independent injections (avg 7.3 windows each)

#### failure_type

| failure_type | n |
|---|---|
| Kubernetes Container Memory Load | 185 |
| Kubernetes Container CPU Load | 120 |
| Kubernetes Container Read I/O Load | 84 |
| Kubernetes Container Network Latency | 72 |
| Node CPU Failure | 60 |
| Kubernetes Container Network Resource Packet Corruption | 60 |
| Kubernetes Container Network Packet Loss | 58 |
| Kubernetes Container Write I/O Load | 49 |
| Node Disk Write I/O Consumption | 27 |
| Node Disk Read I/O Consumption | 26 |
| Node CPU Spiking | 20 |
| Node Memory Consumption | 15 |
| Node Disk Space Consumption | 14 |
| Kubernetes Container Network Resource Packet Duplication | 10 |

#### affected entity

level: service=382, pod=256, node=162

distinct entities: 36 of 800 positives

| entity | n |
|---|---|
| node-5 | 92 |
| recommendationservice | 89 |
| node-6 | 60 |
| adservice | 52 |
| shippingservice-1 | 37 |
| checkoutservice | 36 |
| emailservice | 35 |
| productcatalogservice | 35 |
| frontend-1 | 33 |
| frontend | 32 |
| paymentservice | 29 |
| cartservice | 28 |
| currencyservice | 27 |
| recommendationservice-1 | 24 |
| recommendationservice-0 | 22 |
| recommendationservice-2 | 22 |
| shippingservice | 19 |
| frontend-0 | 17 |
| adservice-1 | 14 |
| shippingservice-0 | 10 |
| currencyservice-2 | 10 |
| node-3 | 10 |
| productcatalogservice-0 | 8 |
| cartservice-2 | 8 |
| productcatalogservice2-0 | 7 |

distinct entities per type: CPU=13, DISK=15, MEMORY=11, NETWORK=22

#### evidence volume per window

| feature | min | median | p90 | max |
|---|---|---|---|---|
| spans | 1 | 28 | 32 | 37 |
| metric_ids | 23 | 113 | 137 | 162 |
| log_ids | 1 | 8 | 12 | 30 |
| series | 23 | 113 | 137 | 162 |
| services | 1 | 9 | 10 | 13 |
| window_seconds | 0.000 | 0.060 | 0.553 | 515.978 |

windows with an empty modality: none

#### diversity

- distinct topology signatures: 1289 (largest group 17 windows)
- duplicated evidence bodies: 0 (0.0%) across 0 groups
- distinct trace_id: 1800


## test split

source: `dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/aiops2022_trace_evidence_sample_1000_test.jsonl`

**test**: 972 windows = 115 positive + 857 negative (positive rate 11.8%)

#### class balance

| anomaly_type | n | share of all | share of positives |
|---|---|---|---|
| NO_ANOMALY | 857 | 88.2% | - |
| MEMORY | 29 | 3.0% | 25.2% |
| NETWORK | 29 | 3.0% | 25.2% |
| CPU | 29 | 3.0% | 25.2% |
| DISK | 28 | 2.9% | 24.3% |

#### date coverage

| date | positive | negative |
|---|---|---|
| 2022-05-01 | 24 | 857 |
| 2022-05-03 | 17 | 0 |
| 2022-05-05 | 30 | 0 |
| 2022-05-07 | 18 | 0 |
| 2022-05-09 | 26 | 0 |

- dates with positives but no negatives: ['2022-05-03', '2022-05-05', '2022-05-07', '2022-05-09']

#### independent fault injections (date x failure_type x entity)

| anomaly_type | injections | windows | windows/injection (max) |
|---|---|---|---|
| CPU | 8 | 29 | 4 |
| DISK | 12 | 28 | 3 |
| MEMORY | 6 | 29 | 5 |
| NETWORK | 20 | 29 | 2 |
| **total** | **46** | **115** | |

- 115 positive windows collapse into 46 independent injections (avg 2.5 windows each)
- **types with <=8 injections (per-type accuracy is not comparable):** CPU=8, MEMORY=6

#### failure_type

| failure_type | n |
|---|---|
| Kubernetes Container CPU Load | 25 |
| Kubernetes Container Memory Load | 24 |
| Kubernetes Container Read I/O Load | 14 |
| Kubernetes Container Write I/O Load | 14 |
| Kubernetes Container Network Packet Loss | 13 |
| Kubernetes Container Network Resource Packet Duplication | 11 |
| Kubernetes Container Network Resource Packet Corruption | 5 |
| Node Memory Consumption | 5 |
| Node CPU Failure | 4 |

#### affected entity

level: pod=63, service=43, node=9

distinct entities: 27 of 115 positives

| entity | n |
|---|---|
| frontend-2 | 12 |
| emailservice | 11 |
| checkoutservice | 10 |
| shippingservice-2 | 6 |
| paymentservice | 6 |
| emailservice-1 | 6 |
| paymentservice-0 | 5 |
| node-5 | 5 |
| frontend | 4 |
| recommendationservice2-0 | 4 |
| cartservice-0 | 4 |
| recommendationservice | 4 |
| node-6 | 4 |
| shippingservice-1 | 4 |
| checkoutservice-0 | 3 |
| adservice2-0 | 3 |
| productcatalogservice | 3 |
| productcatalogservice-0 | 3 |
| currencyservice-0 | 3 |
| currencyservice | 3 |
| recommendationservice-0 | 2 |
| currencyservice-2 | 2 |
| productcatalogservice-2 | 2 |
| emailservice-2 | 2 |
| adservice | 2 |

distinct entities per type: CPU=7, DISK=10, MEMORY=6, NETWORK=15

#### evidence volume per window

| feature | min | median | p90 | max |
|---|---|---|---|---|
| spans | 1 | 32 | 37 | 38 |
| metric_ids | 23 | 118 | 144 | 163 |
| log_ids | 1 | 10 | 15 | 18 |
| series | 23 | 118 | 144 | 163 |
| services | 1 | 10 | 13 | 13 |
| window_seconds | 0.000 | 0.068 | 0.131 | 247.016 |

windows with an empty modality: none

#### diversity

- distinct topology signatures: 937 (largest group 5 windows)
- duplicated evidence bodies: 0 (0.0%) across 0 groups
- distinct trace_id: 972


## train/test leakage checks

- identical trace_id in both splits: 0
- identical evidence body in both splits: 0
- topology signatures: train=1289 test=937 shared=264 (28% of test topologies also occur in train)
- positive injections: train=109 test=46 shared=4 (9% of test injections also in train)

  test injections that also appear in train (the model has seen the same fault):

  - 2022-05-01 | Kubernetes Container CPU Load | paymentservice
  - 2022-05-07 | Node Memory Consumption | node-5
  - 2022-05-09 | Kubernetes Container CPU Load | shippingservice-1
  - 2022-05-09 | Kubernetes Container Write I/O Load | emailservice

- dates: train=['2022-05-01', '2022-05-03', '2022-05-05', '2022-05-07', '2022-05-09']
- dates: test =['2022-05-01', '2022-05-03', '2022-05-05', '2022-05-07', '2022-05-09']


### train: anomaly_type x date

| type \ date | 2022-05-01 | 2022-05-09 | 2022-05-07 | 2022-05-03 | 2022-05-05 | total |
|---|---|---|---|---|---|---|
| NO_ANOMALY | 1000 | 0 | 0 | 0 | 0 | 1000 |
| CPU | 80 | 50 | 20 | 20 | 30 | 200 |
| DISK | 60 | 43 | 42 | 41 | 14 | 200 |
| NETWORK | 24 | 31 | 47 | 62 | 36 | 200 |
| MEMORY | 0 | 75 | 75 | 46 | 4 | 200 |

### train: anomaly_type x affected_entity_level

| type \ level | none | service | pod | node | total |
|---|---|---|---|---|---|
| NO_ANOMALY | 1000 | 0 | 0 | 0 | 1000 |
| CPU | 0 | 50 | 70 | 80 | 200 |
| DISK | 0 | 82 | 51 | 67 | 200 |
| NETWORK | 0 | 130 | 70 | 0 | 200 |
| MEMORY | 0 | 120 | 65 | 15 | 200 |

### test: anomaly_type x date

| type \ date | 2022-05-01 | 2022-05-05 | 2022-05-09 | 2022-05-07 | 2022-05-03 | total |
|---|---|---|---|---|---|---|
| NO_ANOMALY | 857 | 0 | 0 | 0 | 0 | 857 |
| MEMORY | 5 | 9 | 5 | 5 | 5 | 29 |
| NETWORK | 6 | 7 | 7 | 5 | 4 | 29 |
| CPU | 7 | 8 | 7 | 3 | 4 | 29 |
| DISK | 6 | 6 | 7 | 5 | 4 | 28 |

### test: anomaly_type x affected_entity_level

| type \ level | none | pod | service | node | total |
|---|---|---|---|---|---|
| NO_ANOMALY | 857 | 0 | 0 | 0 | 857 |
| MEMORY | 0 | 19 | 5 | 5 | 29 |
| NETWORK | 0 | 15 | 14 | 0 | 29 |
| CPU | 0 | 10 | 15 | 4 | 29 |
| DISK | 0 | 19 | 9 | 0 | 28 |

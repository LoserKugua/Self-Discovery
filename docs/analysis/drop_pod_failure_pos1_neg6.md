# Dropping POD_FAILURE from the aiops2022 split

- dropped type: `POD_FAILURE`
- dry run: False

## aiops2022_trace_evidence_sample_2000_train.jsonl

| | before | after |
|---|---|---|
| windows | 2000 | 1800 |
| positives | 1000 | 800 |
| negatives | 1000 | 1000 |
| positive rate | 50.0% | 44.4% |
| injections | 115 | 109 |

per type before: `{'CPU': 200, 'DISK': 200, 'MEMORY': 200, 'NETWORK': 200, 'POD_FAILURE': 200}`

per type after: `{'CPU': 200, 'DISK': 200, 'MEMORY': 200, 'NETWORK': 200}`

injections per type after: `{'CPU': 18, 'DISK': 30, 'MEMORY': 14, 'NETWORK': 47}`

windows per date after: `{'2022-05-01': 1164, '2022-05-03': 169, '2022-05-05': 84, '2022-05-07': 184, '2022-05-09': 199}`

## aiops2022_trace_evidence_sample_1000_test.jsonl

| | before | after |
|---|---|---|
| windows | 1000 | 972 |
| positives | 143 | 115 |
| negatives | 857 | 857 |
| positive rate | 14.3% | 11.8% |
| injections | 50 | 46 |

per type before: `{'CPU': 29, 'DISK': 28, 'MEMORY': 29, 'NETWORK': 29, 'POD_FAILURE': 28}`

per type after: `{'CPU': 29, 'DISK': 28, 'MEMORY': 29, 'NETWORK': 29}`

injections per type after: `{'CPU': 8, 'DISK': 12, 'MEMORY': 6, 'NETWORK': 20}`

windows per date after: `{'2022-05-01': 881, '2022-05-03': 17, '2022-05-05': 30, '2022-05-07': 18, '2022-05-09': 26}`


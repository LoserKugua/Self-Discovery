# Self-Discovery evaluation diagnosis

- samples: 972
- positives: 115 (each type ~23)
- detection: TP=51 FP=17 FN=64 TN=840 -> P=0.7500 R=0.4435 F1=0.5574
- type accuracy: 35/115 = 0.3043 (95% CI 0.228-0.394)
- format failures: 0

## 1. L2 format layer

- rows without `<class>`: 0
- rows without `<type>`: 0
- attempts > 1: 0
- output tokens: min=1806 median=5732 max=13190

## 2. L1 prediction layer

### detection by date

           value     n  pos   TP   FP  FN       R         type_acc
      2022-05-01   881   24    8   17  16   0.333   6/24 [12%,45%]
      2022-05-03    17   17    9    0   8   0.529   5/17 [13%,53%]
      2022-05-05    30   30   10    0  20   0.333   8/30 [14%,44%]
      2022-05-07    18   18    8    0  10   0.444   5/18 [12%,51%]
      2022-05-09    26   26   16    0  10   0.615  11/26 [26%,61%]

### detection by ground-truth type

           value     n  pos   TP   FP  FN       R         type_acc
             CPU    29   29   18    0  11   0.621  17/29 [41%,74%]
            DISK    28   28   24    0   4   0.857  14/28 [33%,67%]
          MEMORY    29   29    5    0  24   0.172    2/29 [2%,22%]
         NETWORK    29   29    4    0  25   0.138    2/29 [2%,22%]
            None   857    0    0   17   0     nan              n/a

### type confusion

         gt \ pred           CPU          DISK        MEMORY       NETWORK    none/B
               CPU            17             1             0             0        11
              DISK             7            14             3             0         4
            MEMORY             3             0             2             0        24
           NETWORK             2             0             0             2        25

- misses (FN) by gt type: {'DISK': 4, 'MEMORY': 24, 'NETWORK': 25, 'CPU': 11}
- false alarms (FP) by predicted type: {'DISK': 12, 'NETWORK': 2, 'CPU': 3}

## 3. L0 evidence layer

`signal` = robust z-score of the window's own minute against the 3 preceding minutes, on the direct metric of the type. Type T is always scored with T's own pattern set, on positives and negatives alike. If AUC is low the evidence does not separate the class, so no prompt/SFT change can fix it.

            type  n_pos   AUC_z  AUC_rel    z_pos    z_neg  rel_pos  rel_neg  argmax_z
             CPU     29   0.867    0.974    227.2      6.0  105.622    0.569     20/29
            DISK     28   0.814    0.791    387.1      3.1   93.750    1.000      6/28
          MEMORY     29   0.698    0.890     10.0      4.1    0.606    0.004     13/29
         NETWORK     29   0.527    0.548     16.0     12.6    1.315    1.000     15/29

- negatives with any type's signal > 50 z: 260 (30.3% of negatives) -> contaminated negative, or a real anomaly labelled normal
  - by strongest type: {'MEMORY': 27, 'NETWORK': 198, 'DISK': 25, 'CPU': 10}
  - of the 17 false alarms, 12 have signal > 50 z (71%); the remaining 5 fired on weak evidence, which is a threshold/prior problem rather than an evidence problem
- POD_FAILURE rows with a lifecycle log signal: 0/0 -> without it the type is unidentifiable from the shown evidence
- rows citing a non-existent metric ID: 2 (median grounding 1.00)

## 4. What to fix first

- **NETWORK** has evidence AUC 0.548 (relative-change column): the direct metric barely separates positives from negatives. Fix the evidence (metric selection / window alignment / negative filtering) before touching prompts or SFT.
- all negatives come from a single date: precision is measured on a different distribution than recall, so the F1 is not comparable across days. Balance the split by date before drawing conclusions.
- type accuracy 30.4% with only ~23 rows per type: differences under ~10 points between types are noise. Report the CI.

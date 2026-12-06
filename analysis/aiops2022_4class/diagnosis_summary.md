# Self-Discovery evaluation diagnosis

- samples: 972
- positives: 115 (each type ~23)
- detection: TP=92 FP=49 FN=23 TN=808 -> P=0.6525 R=0.8000 F1=0.7188
- type accuracy: 73/115 = 0.6348 (95% CI 0.544-0.717)
- format failures: 0

## 1. L2 format layer

- rows without `<class>`: 0
- rows without `<type>`: 0
- attempts > 1: 0
- output tokens: min=593 median=857 max=2365

## 2. L1 prediction layer

### detection by date

           value     n  pos   TP   FP  FN       R         type_acc
      2022-05-01   881   24   21   49   3   0.875  16/24 [47%,82%]
      2022-05-03    17   17   14    0   3   0.824  12/17 [47%,87%]
      2022-05-05    30   30   22    0   8   0.733  20/30 [49%,81%]
      2022-05-07    18   18    9    0   9   0.500    4/18 [9%,45%]
      2022-05-09    26   26   26    0   0   1.000  21/26 [62%,91%]

### detection by ground-truth type

           value     n  pos   TP   FP  FN       R         type_acc
             CPU    29   29   28    0   1   0.966  25/29 [69%,95%]
            DISK    28   28   28    0   0   1.000  15/28 [36%,70%]
          MEMORY    29   29   19    0  10   0.655  19/29 [47%,80%]
         NETWORK    29   29   17    0  12   0.586  14/29 [31%,66%]
            None   857    0    0   49   0     nan              n/a

### type confusion

         gt \ pred           CPU          DISK        MEMORY       NETWORK    none/B
               CPU            25             2             1             0         1
              DISK             6            15             7             0         0
            MEMORY             0             0            19             0        10
           NETWORK             3             0             0            14        12

- misses (FN) by gt type: {'MEMORY': 10, 'NETWORK': 12, 'CPU': 1}
- false alarms (FP) by predicted type: {'DISK': 21, 'MEMORY': 3, 'NETWORK': 16, 'CPU': 9}

## 3. L0 evidence layer

`signal` = robust z-score of the window's own minute against the 3 preceding minutes, on the direct metric of the type. Type T is always scored with T's own pattern set, on positives and negatives alike. If AUC is low the evidence does not separate the class, so no prompt/SFT change can fix it.

            type  n_pos   AUC_z  AUC_rel    z_pos    z_neg  rel_pos  rel_neg  argmax_z
             CPU     29   0.867    0.974    227.2      6.0  105.622    0.569     20/29
            DISK     28   0.814    0.791    387.1      3.1   93.750    1.000      6/28
          MEMORY     29   0.698    0.890     10.0      4.1    0.606    0.004     13/29
         NETWORK     29   0.527    0.548     16.0     12.6    1.315    1.000     15/29

- negatives with any type's signal > 50 z: 260 (30.3% of negatives) -> contaminated negative, or a real anomaly labelled normal
  - by strongest type: {'MEMORY': 27, 'NETWORK': 198, 'DISK': 25, 'CPU': 10}
  - of the 49 false alarms, 19 have signal > 50 z (39%); the remaining 30 fired on weak evidence, which is a threshold/prior problem rather than an evidence problem
- POD_FAILURE rows with a lifecycle log signal: 0/0 -> without it the type is unidentifiable from the shown evidence
- rows citing a non-existent metric ID: 0 (median grounding 1.00)

## 4. What to fix first

- **NETWORK** has evidence AUC 0.548 (relative-change column): the direct metric barely separates positives from negatives. Fix the evidence (metric selection / window alignment / negative filtering) before touching prompts or SFT.
- all negatives come from a single date: precision is measured on a different distribution than recall, so the F1 is not comparable across days. Balance the split by date before drawing conclusions.
- type accuracy 63.5% with only ~23 rows per type: differences under ~10 points between types are noise. Report the CI.

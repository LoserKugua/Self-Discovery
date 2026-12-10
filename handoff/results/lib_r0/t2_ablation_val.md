# T2 library-block ablation (val)

| variant | mode | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | P | FP | prompt tokens | select agree |
|---|---|---|---|---|---|---|---|---|---|
| baseline | self | 71.88pp | 70.00pp | 55.62pp | 57.26pp | 0.616 | 86 | 8215.8 | 0.0028 |
| baseline | forced | 78.21pp | 79.72pp | 60.62pp | 65.69pp | 0.749 | 44 | 8229.9 | 1.0 |
| system | self | 75.94pp | 76.94pp | 58.75pp | 65.30pp | 0.708 | 54 | 8248.5 | 0.0 |
| system | forced | 79.41pp | 80.56pp | 66.25pp | 71.78pp | 0.750 | 45 | 8262.7 | 1.0 |
| top2 | self | 74.27pp | 73.06pp | 65.00pp | 68.07pp | 0.645 | 77 | 7788.8 | 0.4022 |
| top2 | forced | 79.53pp | 80.56pp | 63.12pp | 67.07pp | 0.747 | 46 | 7803.0 | 1.0 |
| top4 | self | 74.30pp | 71.94pp | 62.50pp | 62.29pp | 0.627 | 87 | 7967.7 | 0.0615 |
| top4 | forced | 78.81pp | 80.28pp | 63.12pp | 69.00pp | 0.754 | 43 | 7981.9 | 1.0 |

Two-call: stage1 self 72.21pp -> stage2 forced 76.74pp; model selections 358/358, agreement with router 0.0028


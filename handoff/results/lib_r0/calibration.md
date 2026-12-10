# T1 calibration (D_probe threshold)

- policy: `pred anomaly = P(class A | A or B) >= tau`; type kept only when stage 1 says anomaly
- tau = **0.060087**, floor precision = 0.60, feasible = True
- D_probe: precision 0.655, recall 0.869, F1 0.747, FP 49, unscored 0

| target | arm | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | P | FP |
|---|---|---|---|---|---|---|---|
| val_self | argmax | 71.88pp | 70.00pp | 55.62pp | 57.26pp | 0.616 | 86 |
| val_self | calibrated | 72.02pp | 70.00pp | 55.62pp | 57.26pp | 0.615 | 87 |
| val_self | Δ (cal − argmax) | +0.15pp | +0.00pp | +0.00pp | +0.00pp | | |
| val_self | P(Δ>0) | 0.544 | 0.340 | 0.000 | 0.000 | | |
| val_forced | argmax | 78.21pp | 79.72pp | 60.62pp | 65.69pp | 0.749 | 44 |
| val_forced | calibrated | 78.44pp | 80.00pp | 60.62pp | 65.69pp | 0.753 | 43 |
| val_forced | Δ (cal − argmax) | +0.23pp | +0.28pp | +0.00pp | +0.00pp | | |
| val_forced | P(Δ>0) | 0.625 | 0.625 | 0.000 | 0.000 | | |

Selection used D_probe only. The sweep in `calibration.json` repeats the target curves for reporting; it never feeds back into tau.


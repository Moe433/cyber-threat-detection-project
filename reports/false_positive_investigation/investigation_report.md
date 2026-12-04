# False-Positive Investigation

## Scope and data

- Dataset: cleaned training CSV only.
- Official UNSW-NB15 test CSV: not loaded or inspected.
- Existing model bundle and official-test reports: read only for SHA-256 verification; none were modified.
- Training rows: 100811
- Training SHA-256: `91e590e347be5ef9a61d70816bc6398d5502197a7db6892635600ec0ffbbfe33`
- Binary class distribution: 0=51661, 1=49150
- Git commit: `db93123fdbd7f8fc93e5c0bfdc9801682e36f0d0`

## Fold and preprocessing configuration

- StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
- Stratification: binary `label` only
- Groups: SHA-256 of canonical raw feature values excluding `id`, `label`, and `attack_cat`
- Every fold creates a fresh `Preprocessor()` fitted only on that fold's training partition.
- Every fold creates a fresh cloned `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)`.
- `attack_cat` was not used as a feature, group, or stratification input.
- Shared feature groups in folds: [0, 0, 0, 0, 0]
- Every training row received exactly one out-of-fold probability.

## Overall out-of-fold ranking

- ROC-AUC: 0.986008
- Average precision / PR-AUC: 0.984111

## Threshold comparison

| Threshold | TN | FP | FN | TP | Accuracy | Precision | Recall | F1 | FPR | FNR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 41774 | 9887 | 19 | 49131 | 0.901737 | 0.832475 | 0.999613 | 0.908420 | 0.191382 | 0.000387 |
| 0.20 | 42651 | 9010 | 141 | 49009 | 0.909226 | 0.844706 | 0.997131 | 0.914612 | 0.174406 | 0.002869 |
| 0.30 | 43984 | 7677 | 535 | 48615 | 0.918541 | 0.863622 | 0.989115 | 0.922118 | 0.148603 | 0.010885 |
| 0.40 | 45588 | 6073 | 1221 | 47929 | 0.927647 | 0.887541 | 0.975158 | 0.929289 | 0.117555 | 0.024842 |
| 0.50 | 47228 | 4433 | 2373 | 46777 | 0.932488 | 0.913435 | 0.951719 | 0.932184 | 0.085809 | 0.048281 |
| 0.60 | 48690 | 2971 | 4074 | 45076 | 0.930117 | 0.938165 | 0.917111 | 0.927518 | 0.057510 | 0.082889 |
| 0.70 | 49821 | 1840 | 6231 | 42919 | 0.919939 | 0.958891 | 0.873225 | 0.914055 | 0.035617 | 0.126775 |
| 0.80 | 50668 | 993 | 9173 | 39977 | 0.899158 | 0.975763 | 0.813367 | 0.887195 | 0.019221 | 0.186633 |
| 0.90 | 51288 | 373 | 13781 | 35369 | 0.859599 | 0.989564 | 0.719613 | 0.833271 | 0.007220 | 0.280387 |
| 0.50 | 47228 | 4433 | 2373 | 46777 | 0.932488 | 0.913435 | 0.951719 | 0.932184 | 0.085809 | 0.048281 |

### Validation-only threshold candidates

- Highest-F1 validation threshold: 0.50
- Highest-F1 validation metrics: F1=0.932184, FPR=0.085809, recall=0.951719
- This threshold is reported as a validation-only metric candidate, not a production recommendation.
- The maximum-F1 threshold is not selected automatically for operations because it gives equal binary-counting priority to precision and recall; it does not encode the cost of missed attacks.

## Main false-positive findings

- At threshold 0.50, normal rows=51661, false positives=4433, FPR=0.085809.

| Analysis | Group | Normal rows | False positives | FPR |
|---|---|---:|---:|---:|
| service | pop3 | 4 | 4 | 1.000000 |
| service | radius | 2 | 2 | 1.000000 |
| proto | rtp | 1 | 1 | 1.000000 |
| service | snmp | 1 | 1 | 1.000000 |
| state | INT | 2536 | 859 | 0.338722 |
| service | ftp | 1213 | 235 | 0.193735 |
| ct_dst_sport_ltm_quartile | (1.0, 46.0] | 1402 | 258 | 0.184023 |
| dur_range | (1,10] | 8032 | 1470 | 0.183018 |
| proto | igmp | 17 | 2 | 0.117647 |
| ct_srv_src_quartile | (1.0, 2.0] | 7632 | 875 | 0.114649 |
| service | - | 32547 | 3688 | 0.113313 |
| ct_src_dport_ltm_quartile | (1.0, 46.0] | 11846 | 1338 | 0.112950 |
| ct_srv_src_quartile | (2.0, 4.0] | 12819 | 1270 | 0.099072 |
| ct_dst_ltm_quartile | (1.0, 2.0] | 11616 | 1138 | 0.097968 |
| state | FIN | 36508 | 3562 | 0.097568 |

## Feature-importance diagnostics

| Feature | Mean importance | Std |
|---|---:|---:|
| sttl | 0.122287 | 0.003813 |
| ct_state_ttl | 0.113285 | 0.008184 |
| dttl | 0.093403 | 0.004618 |
| ackdat | 0.061135 | 0.000893 |
| dload | 0.060040 | 0.004136 |
| synack | 0.041025 | 0.003367 |
| ct_srv_dst | 0.033814 | 0.001358 |
| tcprtt | 0.033507 | 0.001705 |
| rate | 0.030410 | 0.001953 |
| dinpkt | 0.029456 | 0.001039 |
| ct_dst_src_ltm | 0.029239 | 0.001269 |
| dbytes | 0.026620 | 0.001859 |
| sbytes | 0.025023 | 0.000816 |
| smean | 0.023704 | 0.000578 |
| sinpkt | 0.023695 | 0.002944 |

### Constant or low-information features

- Raw or engineered features with only one distinct value in the cleaned training dataset:
`is_unknown_service`, `is_long_conn`, `is_rejected`
- Constant features have no fold-level predictive power unless a transform or future data state causes them to change.

## Interpretation

### Measured

- The findings above are measured from out-of-fold probabilities and labels.
- Any feature-pattern rates describe associations in this cleaned training validation data.
- They do not establish a causal reason for false positives.

### Hypotheses

- False positives may be concentrated in normal traffic whose raw features overlap attack traffic.
- Protocol, service, state, or duration effects may reflect repeated traffic patterns rather than causal behavior.
- High-importance features may be proxying data acquisition patterns or network-address-like counts.
- Class overlap and dataset artifact structure may limit the model's ability to separate normal traffic.

### Operational trade-off

- Raising the threshold generally reduces attack alerts and false positives but increases missed attacks.
- Lowering the threshold usually catches more attacks but sends more normal traffic to alerts.
- False negatives can enable undetected intrusion, while false alarms add analyst cost and may cause alert fatigue.
- The threshold should therefore be chosen against an explicitly defined operational false-negative budget, not by validation F1 alone.

## Suitability assessment

This pipeline appears suitable for a technical intrusion-detection demonstration because it has strong out-of-fold ranking and fold isolation.
It should not be considered operationally ready without a defined alert budget, deployment context, threshold policy, and independent real-world validation.

## Recommended next steps

- Add a cost-sensitive threshold policy based on estimated analyst cost and missed-attack cost.
- Continue false-positive review by protocol, service, state, duration, and repeated feature patterns.
- Use time-aware or deployment-representative validation where available.
- Test calibration quality and probability reliability.
- Consider further model families only after preserving the same grouped validation and preprocessing isolation.

## Protected artifact verification

- `phase_b_pipeline.joblib`: `c13b78cc13078ab6065d09c6110a28905a72f756e97c248e50248a094e08ade9`
- `test_metrics.json`: `925701877fed857af81e4577369f156549bfdff8bd2c633c30e87d04be80a362`
- `test_report.md`: `ed317f60b56d31c4aae6f17366e1ad0f399f7958dd2c95ae510e25eb8b645f4f`
- `confusion_matrix.png`: `5158aa2f61c43865816f34f9a790f122786b54fe437d1f0f2f497e719517b211`

## Environment

- Python: 3.12.10
- pandas: 3.1.2
- NumPy: 2.5.5
- scikit-learn: 1.9.1
- matplotlib: 3.11.2

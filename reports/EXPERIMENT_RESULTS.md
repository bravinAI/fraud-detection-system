# Fraud Detection Experiments — Initial Cloud-Jupyter Run

**Run date:** 2026-11-30  
**Environment:** Persistent cloud Jupyter workspace  
**Status:** Initial benchmark completed; Colab notebook files have not yet been re-executed end-to-end.

This report records measured results from Python experiments run in a separate cloud Jupyter session against the two source datasets. It does not claim that the committed Colab notebook files contain these execution outputs. The raw datasets and fitted model objects were kept out of the GitHub repository.

## 1. Credit-card fraud

### Dataset and quality checks

Source: [Kaggle — ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- Rows: 284,807
- Columns: 31 (30 predictors plus `Class`)
- Fraud cases: 492 (0.17275%)
- Missing values: 0
- Exact duplicate rows reported by `DataFrame.duplicated()`: 1,081
- `Time` was non-decreasing in the source file.
- Duplicate rows were retained; they were not removed before splitting.

### Chronological split

The rows were kept in chronological `Time` order and split 60% / 20% / 20%.

| Partition | Rows | Fraud cases | Fraud prevalence |
|---|---:|---:|---:|
| Train | 170,884 | 360 | 0.2107% |
| Validation | 56,961 | 57 | 0.1001% |
| Test | 56,962 | 75 | 0.1317% |

### Model and training sample

- Model: Random Forest classifier
- Trees: 250
- Maximum depth: 14
- Minimum samples per leaf: 2
- Feature selection per split: square-root strategy
- Random seed: 73
- Predictors: `Time`, `Amount`, and `V1`–`V28`; `Class` was the target.
- Training sample: all 360 fraud rows plus 7,200 randomly selected legitimate rows (20:1 negative-to-positive ratio; 7,560 rows total).
- The threshold was selected by maximizing validation F2 and then frozen before test evaluation.

### Results

| Metric | Validation | Held-out test |
|---|---:|---:|
| Average precision (PR-AUC) | 0.756712 | **0.786211** |
| ROC-AUC | 0.968642 | **0.981724** |
| Precision | 0.913043 | **0.881356** |
| Recall | 0.736842 | **0.693333** |
| F1 | 0.815534 | **0.776119** |
| F2 | 0.766423 | **0.724234** |
| Brier score | 0.001441 | **0.001287** |
| True positives | 42 | **52** |
| False positives | 4 | **7** |
| False negatives | 15 | **23** |
| True negatives | 56,900 | **56,880** |

Validation-selected threshold: **0.730232**.

The held-out test result means the model identified 52 of 75 fraud cases while raising 7 false alerts in 56,962 transactions. This is a promising benchmark result, not proof of production readiness. The test period contains only 75 fraud cases, so the estimate has sampling uncertainty.

## 2. PaySim mobile-money fraud

### Dataset and quality checks

Source: [Kaggle — PaySim1](https://www.kaggle.com/datasets/ealaxi/paysim1)

- Rows: 6,362,620
- Fraud cases: 8,213 (0.12908%)
- Missing values: 0
- Transaction types: PAYMENT, CASH_OUT, CASH_IN, TRANSFER, and DEBIT.
- PaySim is a **synthetic simulator dataset**, not actual M-Pesa transaction data.
- `nameOrig` and `nameDest` were excluded from model features.
- `isFlaggedFraud` was excluded because it is a pre-existing rule-based flag closely tied to the target.

### Chronological split

The data were processed in chunks. Split boundaries were chosen at the 70th and 85th percentiles of cumulative transaction rows, preserving the order of simulation steps:

- Train: step 1–323
- Validation: step 324–378
- Test: step 379–743

| Partition | Rows | Fraud cases | Fraud prevalence |
|---|---:|---:|---:|
| Train | 4,463,587 | 3,643 | 0.0816% |
| Validation | 980,416 | 564 | 0.0575% |
| Test | 918,617 | 4,006 | 0.4361% |

The sharp increase in fraud prevalence in the test period is important distribution shift. A threshold selected on validation may not transfer well to the later test period.

### Training sample and model

The training sample retained all 3,643 fraud rows and randomly sampled 2.5% of legitimate training rows:

- Sampled legitimate rows: 111,458
- Total training rows: 115,101
- Model: Random Forest, 120 trees, maximum depth 12, minimum leaf size 5, square-root feature strategy, random seed 2026.
- Validation and test metrics were calculated on every row in their respective periods using chunked inference.

### Balance-rich feature sensitivity run

The first feature set included transaction step and type, amount, original and destination balances, log amount, and balance-difference features. Its validation and test results were almost perfect:

| Metric | Validation | Held-out test |
|---|---:|---:|
| Average precision (PR-AUC) | 1.000000 | 0.999999 |
| ROC-AUC | 1.000000 | 1.000000 |
| Precision | 1.000000 | 1.000000 |
| Recall | 1.000000 | 0.998003 |
| F2 | 1.000000 | 0.998402 |
| False positives | 0 | 0 |
| False negatives | 0 | 8 |

Validation-selected threshold: **0.774152**.

**Interpretation warning:** These near-perfect metrics should not be treated as evidence of real-world fraud-detection performance. The balance variables closely encode PaySim's synthetic fraud-generation process. For example, among the 8,213 fraud rows, 8,053 had `newbalanceOrig == 0`, and 8,034 had `oldbalanceOrg` approximately equal to `amount`. The model's most important features were the engineered origin-balance discrepancy and `newbalanceOrig`. These are simulator-specific patterns and create a serious generalization risk.

### Reduced feature run — excludes all account-balance fields

To test dependence on those synthetic patterns, a second model used only:

- Simulation step
- Transaction amount and `log1p(amount)`
- One-hot encoded transaction type

All account-balance fields and balance-difference features were removed. The same training sample strategy and chronological validation/test periods were used.

| Metric | Validation | Held-out test |
|---|---:|---:|
| Average precision (PR-AUC) | 0.158754 | **0.253528** |
| ROC-AUC | 0.912008 | **0.917914** |
| Precision | 0.288952 | **0.789109** |
| Recall | 0.180851 | **0.198952** |
| F2 | 0.195477 | **0.233944** |
| False positives | 251 | **213** |
| False negatives | 462 | **3,209** |
| True positives | 102 | **797** |

Validation-selected threshold: **0.537941**.

This reduced model is a more conservative sensitivity benchmark, but its low recall is a major weakness. The change in fraud prevalence between validation and test also affects the precision-recall trade-off. Neither PaySim result should be presented as expected performance on a real mobile-money service.

## 3. Cross-dataset interpretation

The two datasets are not directly comparable: they represent different transaction processes, feature sets, time structures, and fraud-generation mechanisms.

- The credit-card model achieved PR-AUC 0.7862 on its held-out period with 52/75 fraud cases detected and 7 false alerts.
- The PaySim no-balance model achieved PR-AUC 0.2535, but detected only 797/4,006 test fraud cases at the validation-selected threshold.
- The balance-rich PaySim model's near-perfect score is a synthetic-data sensitivity warning, not the headline result.
- Accuracy is not a useful primary metric for these highly imbalanced datasets. Average precision, precision, recall, F-scores, and the confusion matrix are more informative.

## 4. Reproducibility and limitations

- Dataset source files are not committed. Download them from the linked Kaggle dataset pages and review their terms.
- The run used fixed random seeds and recorded split boundaries and model parameters above.
- No fitted model binary, raw CSV, Kaggle credential, or row-level prediction file was committed.
- The repository's Colab notebooks remain walkthroughs; they have not yet been re-executed end-to-end in Colab. The figures in this report come from the separate cloud-Jupyter run.
- The credit-card source has only two days of anonymized transactions and 492 fraud cases.
- PaySim is synthetic. Its balance fields can reveal simulator rules, and its fraud prevalence shifts substantially across time periods.
- A real system would require cost-sensitive threshold selection, calibrated probabilities, out-of-time monitoring, human review, privacy and fairness assessment, drift detection, and operational controls.

**Conclusion:** The credit-card benchmark is a useful initial portfolio result. The PaySim experiment is valuable mainly because the feature ablation exposes how synthetic simulator patterns can make a model look unrealistically strong.

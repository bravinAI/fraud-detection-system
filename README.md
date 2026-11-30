# Fraud Detection System: Credit Cards and Mobile Money

An end-to-end machine-learning portfolio project comparing two imbalanced fraud-detection problems:

1. **Credit-card fraud** — the ULB / Worldline benchmark (284,807 transactions; 492 fraud cases).
2. **Mobile-money fraud** — PaySim, a **synthetic** mobile-money simulator dataset (6,362,620 transactions; 8,213 fraud cases).

The project emphasizes chronological validation, leakage checks, precision-recall trade-offs, and reproducibility. It is an educational portfolio project, not a production payment authorization system.

## Open in Google Colab

- [Credit-card fraud notebook](https://colab.research.google.com/github/bravinAI/fraud-detection-system/blob/main/notebooks/01_credit_card_fraud.ipynb)
- [PaySim mobile-money notebook](https://colab.research.google.com/github/bravinAI/fraud-detection-system/blob/main/notebooks/02_mobile_money_paysim.ipynb)
- [Cross-dataset comparison notebook](https://colab.research.google.com/github/bravinAI/fraud-detection-system/blob/main/notebooks/03_cross_dataset_comparison.ipynb)

## Initial cloud-Jupyter benchmark

The first memory-conscious experiments have been run and documented in [reports/EXPERIMENT_RESULTS.md](reports/EXPERIMENT_RESULTS.md).

| Dataset / model | Held-out PR-AUC (average precision) | ROC-AUC | Precision | Recall |
|---|---:|---:|---:|---:|
| Credit card — Random Forest | 0.7862 | 0.9817 | 0.8814 | 0.6933 |
| PaySim — reduced model (no balance fields) | 0.2535 | 0.9179 | 0.7891 | 0.1990 |

For the credit-card test period, the selected validation threshold produced 52 true fraud detections, 23 missed fraud cases, and 7 false alerts. For PaySim, the no-balance model's low recall and the large change in fraud prevalence between validation and test periods are important limitations.

A separate PaySim model using account-balance fields achieved almost perfect scores. The report treats that as a **simulator-pattern sensitivity check**, not as credible evidence of real-world fraud performance: PaySim's synthetic fraud-generation rules are strongly reflected in its balance fields.

**Execution note:** These metrics were produced in a separate persistent cloud Jupyter session using the settings documented in the report. The Colab notebooks remain reusable walkthroughs and have not yet been re-executed end-to-end in Colab. Do not interpret the report as a claim that the committed notebook files contain these execution outputs.

## Repository structure

```text
fraud-detection-system/
├── data/                 # Raw and processed data are excluded from Git
├── notebooks/            # Colab/Jupyter walkthroughs
├── reports/              # Experiment results and results template
├── src/                  # Reusable data and evaluation utilities
├── tests/                # Lightweight unit tests
├── requirements.txt
└── README.md
```

## Datasets and attribution

### Credit-card benchmark

Download `creditcard.csv` from [Kaggle — ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). The dataset contains two days of European cardholder transactions from September 2013. `V1`–`V28` are PCA-transformed features; the original confidential variables are not supplied. `Time` and `Amount` are retained in the public file. The dataset has 492 fraud cases among 284,807 transactions (about 0.1728%). Review the dataset page and its terms before use or redistribution.

Place the CSV at `data/raw/credit_card/creditcard.csv`.

### Mobile-money benchmark

Download PaySim from [Kaggle — PaySim1](https://www.kaggle.com/datasets/ealaxi/paysim1). PaySim is **synthetic**: it simulates mobile-money activity based on patterns from a real service. It is not actual M-Pesa data and should not be described as such. The full CSV is commonly named `PS_20174392719_1491204439457_log.csv`.

Place the CSV at `data/raw/mobile_money/PS_20174392719_1491204439457_log.csv`.

The project does not redistribute either raw dataset. Follow the dataset providers' terms and cite the original sources in derivative work.

## Run in Google Colab

1. Open one of the Colab links above.
2. In the Colab left sidebar, upload the relevant CSV to the session, or mount Drive and point `DATA_PATH` to your Drive copy.
3. Run the notebook from top to bottom.
4. Save your generated metrics and model artifacts separately if needed. Do not commit raw data, credentials, or model binaries to this repository.

For local Jupyter, clone the repository, install requirements, and place the datasets in the paths above:

```bash
git clone https://github.com/bravinAI/fraud-detection-system.git
cd fraud-detection-system
python -m pip install -r requirements.txt
jupyter lab
```

## Methodology and safeguards

- Use time-ordered train, validation, and test splits to reduce future-to-past leakage.
- Choose the alert threshold using validation data only; report final metrics on the untouched test period.
- Report average precision / PR-AUC, precision, recall, F1, F2, ROC-AUC, confusion matrix, and false positives. Accuracy is not the primary metric for rare fraud.
- For PaySim, exclude `isFlaggedFraud` because it is an existing rule-based flag closely tied to the target, and exclude account identifiers (`nameOrig`, `nameDest`) from model features.
- Inspect synthetic-data shortcuts and feature ablations. Near-perfect results on PaySim can reflect its simulator rules rather than transferable fraud-detection ability.
- For PaySim, train on a reproducible sample of the training period to control memory use, then evaluate on the full validation and test periods.
- Fit transformations on training data only. Never resample or scale before splitting.

## Limitations

- The credit-card data are anonymized and cover only two days; performance may not generalize to current payment systems.
- The credit-card source contains exact duplicate rows; the initial benchmark retained them and used a chronological split.
- PaySim is synthetic and its fraud-generation process is simplified; it is not evidence of real-world M-Pesa fraud performance.
- PaySim's fraud prevalence changes substantially across the chosen chronological periods, so a threshold selected on validation may not transfer to later data.
- Thresholds depend on the cost of missed fraud and false alerts. This project uses an illustrative F2 selection and does not model a bank's actual costs.
- Human review, monitoring, privacy, fairness, drift, and operational controls would be required before any real deployment.
- Raw datasets and fitted model binaries are not included in this repository.

## Author

Bravin Sabata — Statistics undergraduate, JKUAT.

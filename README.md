# Federated Expert-Fusion Framework for Cross-Bank Fraud Detection

Federated learning (FL) plus per-bank expert fusion for detecting fraud and money laundering across simulated bank silos that cannot legally pool their transaction data.

## Participants

- Shreeshailya Patil - shreeshailya.patil@student.uts.edu.au
- Yike Li - yike.li-1@student.uts.edu.au
- Nicolás Ordoñez Chala - nicolas.ordonezchala@student.uts.edu.au
- Dinh Tan Nguyen - dinhtan.nguyen@student.uts.edu.au
- Sai Ho Ling - steve.ling@uts.edu.au

## Datasets

| Dataset | Size | Fraud Rate | Features | URL |
|---|---|---|---|---|
| ULB Credit Card Fraud | 284,807 txns | 0.172% | 29 (PCA) | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| SAML-D | 9.5M txns | 0.10% | 10 engineered | https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml |
| IBM AML (HI-Small) | ~5.1M txns | 0.10–0.21% | tabular | https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml |

## Pipeline

1. **Per-bank local specialists** -> each bank trains XGBoost/LightGBM/CatBoost on its private slice.
2. **Federated MLP aggregation** -> banks jointly train a shared MLP backbone (FedAvg/FedProx/FedNova/PersFL), never sharing raw data.
3. **Expert-fusion gating** -> at inference each bank blends its own trees with the federated backbones via a fusion gate.

## Stack

**Language:** Python 3.12

**Data Processing:** imbalanced-learn (SMOTE), StandardScaler

**Compute:** Kaggle, NVIDIA Tesla P100 16GB

## ML Algorithms

| Algorithm | Type | Key Params |
|---|---|---|
| XGBoost | Tree expert | n_estimators=200, max_depth=6 |
| LightGBM | Tree expert | n_estimators=200, max_depth=6 |
| CatBoost | Tree expert | iterations=200, depth=6 |
| FedAvg | FL backbone | 20 rounds × 5 local epochs |
| FedProx | FL backbone | proximal term μ=0.01 |
| FedNova | FL backbone | normalizes for uneven local steps |
| PersFL | FL backbone | 50/50 local/global weight blend |
| Fusion Static | Gate | uniform weights (1/7 per expert) |
| Fusion Performance | Gate | weighted by validation F2 |
| Fusion Confidence | Gate | weighted by mean distance from decision boundary |
| Fusion Typology-Aware† | Gate (oracle) | weighted by validation F1 per fraud type; upper bound only |

## Mixture of Experts & Federated Learning

Federated Learning trains a shared MLP backbone across 4 simulated banks without centralizing data, comparing four aggregation strategies: FedAvg, FedProx, FedNova, and PersFL. Data is partitioned non-IID via a Dirichlet(α) draw over each bank's share of fraud cases (α ∈ {0.05, 0.10, 0.50}), with smaller α producing stronger skew across banks.

At inference, each bank runs a lightweight Mixture-of-Experts-style fusion gate: a weighted average of fraud probabilities across 7 experts (the 4 shared federated backbones plus the bank's own 3 local tree experts, which never leave the bank). Gate weights are per-bank scalars set on the validation fold computed under one of four schemes: Static (uniform), Performance (validation F2), Confidence (distance from the decision boundary), or the oracle Typology-Aware† gate (routes on ground-truth fraud type, upper bound only, not deployable).

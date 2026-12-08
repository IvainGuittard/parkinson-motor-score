# Parkinson's Disease: Predicting the Motor Score from Longitudinal Visits

Project for the [Challenge Data (ENS) challenge #159](https://challengedata.ens.fr/participants/challenges/159/): predict the MDS-UPDRS motor score of Parkinson's disease patients at each clinical visit, from demographic, genetic, medication and ON/OFF motor score data.

The data is **longitudinal**: about 7,000 training patients, each followed over 4 to 12 visits, with a large share of structured missing values. The work therefore focuses on two points: exploiting the dependence between visits of the same patient, and handling missing values without destroying the information they carry.

All the analysis and modeling is in a single notebook: [`Data_challenge_Guittard_Ivain.ipynb`](Data_challenge_Guittard_Ivain.ipynb) (written in French).

## Results

All scores are RMSE (in motor score points) from 5-fold cross-validation **grouped by patient** (`GroupKFold`), so that each model is evaluated on patients it has never seen, as on the test set.

| Model | Validation RMSE |
|---|---|
| Baseline: gradient boosting on raw features | 7.38 |
| Gradient boosting + patient history features | 3.63 |
| Multilayer perceptron (MLP) | 3.67 |
| Weighted average of gradient boosting and MLP | 3.51 |
| **Bidirectional GRU (RNN), 5-seed ensemble** | **2.61** |

## Approach

**1. Data analysis**
- Consistency checks: value ranges, ages, ON vs OFF scores.
- Missing values: they are not random but follow the treatment protocol (untreated patients have no ON score or medication dose). Their pattern evolves along the follow-up and is predictive of the target, so they are kept as information rather than blindly imputed.
- Test set audit: the missing `age_at_diagnosis` values of the test set were found to have been filled by the organizers with the mean of the other test patients. The same protocol is applied to the training set for consistency.

**2. Feature engineering**
Each visit is enriched with information from the patient's other visits: disease duration, visit number, number of visits, time to the previous and next visits, previous and next ON/OFF scores, and per-patient means.

**3. Models**
- `HistGradientBoostingRegressor`: native handling of missing values and categorical features.
- MLP: median imputation with missing-value indicators, scaling and one-hot encoding.
- Weighted blend of both, with the weight chosen on out-of-fold predictions.
- **Bidirectional GRU** (PyTorch): each patient is a sequence of visits, so every prediction uses the patient's whole history, past and future. Two GRU layers with a skip connection, masked MSE loss on padded sequences, AdamW, OneCycleLR scheduler, gradient clipping and an ensemble of 5 seeds. The hand-made lag features become redundant for this model and are removed, which improves its score.

## Repository structure

```
.
├── Data_challenge_Guittard_Ivain.ipynb   # full analysis and models (French)
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook Data_challenge_Guittard_Ivain.ipynb
```

The challenge data is not included in this repository. Download it from the [challenge page](https://challengedata.ens.fr/participants/challenges/159/) (free registration required) and place the three files next to the notebook:

```
X_train_6ZIKlTY.csv
y_train_lXj6X5y.csv
X_test_oiZ2ukx.csv
```

## Author

Ivain Guittard

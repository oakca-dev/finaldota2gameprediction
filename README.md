# Dota 2 Match Outcome Prediction

## Project Overview

This project explores whether machine learning can predict the outcome of a Dota 2 match using **hero composition** and **early-game team performance**.

Using publicly available match data, I compare several classification models and evaluate how much predictive information each feature group provides.

## Research Question

**Can machine learning models predict the outcome of a Dota 2 match using hero composition and early-game team performance?**

## Dataset

The project uses the public [Dota 2: Predicting Match Outcome dataset](https://www.kaggle.com/competitions/dota-2-prediction/data) from Kaggle.

- Approximately 409,786 usable matches.
- Target variable: `radiant_win`
  - `True`: Radiant wins.
  - `False`: Dire wins.
- Radiant wins: approximately 51.76%.
- Dire wins: approximately 48.24%.

The majority-class baseline is approximately **51.76% accuracy**.

The Kaggle test dataset does not include outcome labels, so model comparisons use cross-validation on the labeled training data.

## Features

Two groups of predictors are examined.

### 1. Hero Composition

The selected hero features identify the five Radiant heroes and five Dire heroes:

- `r1_hero` through `r5_hero`
- `d1_hero` through `d5_hero`

Hero identifiers are treated as categorical features and one-hot encoded.

### 2. Early-Game Team Performance

The numerical features represent the difference between the two teams:

- `gold_difference`
- `xp_difference`
- `lh_difference` (last-hit difference)
- `kill_difference`

Missing numerical values are imputed using the median, and numerical features are standardized where required.

## Methodology

The project follows these steps:

1. Load and inspect the dataset.
2. Clean the data and examine missing values.
3. Perform exploratory data analysis (EDA).
4. Analyze team performance, first blood, and hero selection patterns.
5. Create hero-composition and early-game performance features.
6. Build preprocessing and modeling pipelines.
7. Compare feature groups using Logistic Regression.
8. Extend the analysis using Random Forest, XGBoost, and Gradient Boosting.
9. Tune hyperparameters using `GridSearchCV`.
10. Evaluate models using accuracy, precision, recall, F1-score, and macro F1-score.

### Model Validation

Model performance is evaluated using **5-fold stratified cross-validation** with shuffling and a fixed random seed.

Preprocessing is included in the modeling pipelines so that imputation, encoding, and scaling are fitted within each training fold.

## Results

### Logistic Regression: Feature Group Comparison

| Feature Set | Mean CV Accuracy | Improvement over Baseline |
|---|---:|---:|
| Majority-class baseline | 51.76% | — |
| Early-game performance | 60.93% | +9.17 percentage points |
| Hero composition | 59.62% | +7.86 percentage points |
| Combined features | **65.22%** | **+13.46 percentage points** |

The combined feature set performed best, suggesting that hero composition and early-game team performance provide complementary predictive information.

### Model Extension: Classifier Comparison

| Model | Accuracy | Precision | Recall | F1-score | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | **65.22%** | **65.73%** | **68.53%** | **67.10%** | **65.11%** |
| XGBoost | 63.81% | 64.24% | 67.85% | 66.00% | 63.66% |
| Random Forest | 63.38% | 63.95% | 67.06% | 65.47% | 63.25% |
| Gradient Boosting | 62.59% | 63.08% | 66.87% | 64.92% | 62.43% |

Logistic Regression achieved the highest scores across the reported metrics. XGBoost was the strongest tree-based model but did not outperform Logistic Regression.

*Precision, recall, and F1-score are reported for the positive class, Radiant win. Macro F1 averages the F1-scores of both classes.*

## Key Findings

- Early-game team performance was more predictive than hero composition when each feature group was used independently.
- Combining hero composition and early-game performance improved mean cross-validation accuracy to 65.22%.
- Logistic Regression outperformed the tested tree-based models on the selected features and evaluation setup.
- The models performed meaningfully better than the 51.76% majority-class baseline, although predicting match outcomes remains challenging.

## Limitations

- The models use a limited set of hero and early-game performance features.
- The Kaggle test split does not contain outcome labels, so a labeled holdout-test accuracy is not reported.
- The same five-fold splits were used for hyperparameter tuning and subsequent evaluation. This may result in somewhat optimistic performance estimates.
- Nested cross-validation or an untouched holdout set would provide a more independent estimate of generalization.
- Hero identifiers are represented by player slots. A future approach could use a team-order-independent representation of hero composition.

## Future Work

Potential extensions include:

- Evaluate models using nested cross-validation or an untouched holdout set.
- Explore additional match features and alternative representations of hero composition.
- Examine feature importance and model explanations.
- Investigate different early-game snapshots, if supported by the dataset.

## Tools and Technologies

- Python
- pandas and NumPy
- Matplotlib and Seaborn
- scikit-learn
- XGBoost
- Jupyter Notebook

## Repository Contents

- `dota2_match_prediction.ipynb` — notebook containing data preparation, exploratory analysis, modeling, evaluation, and conclusions.
- `README.md` — project overview, methodology, results, and limitations.

The Kaggle dataset is not included in this repository. Download it from the [Kaggle competition data page](https://www.kaggle.com/competitions/dota-2-prediction/data).

## Running the Project

1. Clone this repository.
2. Download the dataset from Kaggle.
3. Place the training CSV file where the notebook expects it, or update the notebook's data-loading path.
4. Install the required packages:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter

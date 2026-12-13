# Credit Card Fraud Detection

A machine-learning project focused on identifying potentially fraudulent credit-card transactions in a highly imbalanced classification dataset.

## Problem

Fraud detection is challenging because fraudulent transactions are rare compared with legitimate transactions. A model that predicts every transaction as legitimate can achieve deceptively high accuracy while failing to identify fraud. Evaluation should therefore consider precision, recall, F1-score, and the confusion matrix—not accuracy alone.

## Dataset

This project references the [Credit Card Fraud Detection dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

The commonly distributed dataset contains 284,807 transactions, including 492 labelled as fraud. Features include anonymised PCA components, transaction time, amount, and the binary target `Class` (1 = fraud, 0 = legitimate). Check the downloaded file and dataset version before reproducing results.

## Project workflow

1. Inspect the data, target distribution, missing values, and duplicate records.
2. Explore transaction amount and time patterns.
3. Split the data using a stratified strategy to preserve class proportions.
4. Fit preprocessing steps on training data only to avoid data leakage.
5. Train and compare suitable classification baselines.
6. Evaluate using precision, recall, F1-score, PR-AUC where available, and a confusion matrix.
7. Discuss the trade-off between catching fraud and generating false alarms.

## Tools

- Python
- Pandas and NumPy
- scikit-learn
- Matplotlib and Seaborn
- Jupyter Notebook (if used in the project workflow)

## Getting started

1. Clone this repository.
2. Download the dataset from Kaggle (the dataset is not included here).
3. Place the CSV in the data location expected by the notebook or script.
4. Install the dependencies used by the project.
5. Run the notebook or script from top to bottom.

> The exact notebook/script entry point and dependency list should be confirmed against the files in this repository before treating these steps as a verified run command.

## Important evaluation notes

- Do not rely on accuracy alone for an imbalanced dataset.
- Do not apply oversampling or scaling before the train/test split.
- Use a validation strategy for model selection and keep the test set for final evaluation.
- Report the class distribution and decision threshold alongside metrics.

## Limitations and future improvements

- Compare a simple baseline with class-weighted and resampling approaches.
- Tune the decision threshold using validation data.
- Add cross-validation and reproducible random seeds.
- Document measured results, including the confusion matrix and precision-recall curve.

## Data and responsible use

This is an educational portfolio project. Predictions should not be used as the sole basis for real financial decisions or transaction blocking.
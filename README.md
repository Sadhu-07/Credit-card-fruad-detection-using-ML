# Credit Card Fraud Detection — Machine Learning

A reproducible machine-learning project for classifying legitimate and potentially fraudulent transactions using the **Credit Card Fraud Detection Dataset 2023**.

The repository contains the original exploratory notebook and a separate, modular training pipeline. The original notebook is preserved; the new workflow is added alongside it so the project can be reviewed and run more consistently.

## Project at a glance

- **Task:** Binary classification
- **Target:** `Class` — 0 = legitimate, 1 = fraud
- **Dataset:** Credit Card Fraud Detection Dataset 2023
- **Features:** `V1`–`V28` and `Amount`
- **Identifier:** `id` — excluded from model inputs
- **Models:** Logistic Regression baseline and HistGradientBoosting
- **Model selection:** Validation average precision (PR-AUC)
- **Threshold selection:** Validation-set F1 score
- **Final evaluation:** Held-out test set

## Dataset

Download the dataset from the publisher's Kaggle page:

[Credit Card Fraud Detection Dataset 2023](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023)

Save the CSV as:

```text
data/creditcard_2023.csv
```

The raw dataset is not included in this repository. See [data/README.md](data/README.md) for setup instructions and dataset handling notes.

### Important dataset context

The original notebook's saved outputs report **568,630 rows**, **31 columns**, and **284,315 observations in each target class** (a 50/50 class distribution). Confirm these statistics against the exact CSV you download.

This is a balanced 2023 dataset and should not be confused with the older European cardholder dataset containing 284,807 transactions and a very small fraud share. Results on this balanced dataset do not establish real-world performance on naturally imbalanced transaction streams.

The original notebook also records a strong correlation between `id` and `Class` (approximately 0.864). The identifier is therefore excluded from model inputs. This association is a dataset-quality warning worth investigating; identifiers should not be treated as meaningful transaction attributes.

## Repository structure

```text
.
├── Credit Card Fruad detection.ipynb   # Original notebook, preserved
├── data/
│   └── README.md                       # Dataset download instructions
├── src/
│   ├── __init__.py
│   └── fraud_detection.py              # Reproducible training pipeline
├── tests/
│   └── test_fraud_detection.py         # Unit tests for core workflow
├── artifacts/                          # Generated outputs (not committed)
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

Python 3.10+ is recommended.

```bash
git clone https://github.com/Sadhu-07/Credit-card-fruad-detection-using-ML.git
cd Credit-card-fruad-detection-using-ML

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download the CSV from Kaggle and place it at `data/creditcard_2023.csv`.

## Run the training pipeline

```bash
python -m src.fraud_detection --data data/creditcard_2023.csv
```

Optional arguments:

```bash
python -m src.fraud_detection \
  --data data/creditcard_2023.csv \
  --target Class \
  --id-column id \
  --output-dir artifacts \
  --seed 42
```

The pipeline:

1. Validates the input file and binary target.
2. Excludes the identifier column from the features.
3. Creates stratified training, validation, and test partitions.
4. Fits preprocessing only inside each model pipeline.
5. Trains Logistic Regression and HistGradientBoosting candidates.
6. Selects the candidate with the highest validation average precision.
7. Selects a classification threshold using validation-set F1.
8. Evaluates the selected model once on the held-out test set.
9. Saves the model, metrics, predictions, and evaluation plots.

## Generated outputs

After a successful run, the `artifacts/` directory contains:

| File | Description |
| --- | --- |
| `fraud_detection_model.joblib` | Selected fitted model, threshold, and feature names |
| `metrics.json` | Split sizes, validation scores, and test metrics |
| `test_predictions.csv` | Test labels, predicted probabilities, and thresholded predictions |
| `precision_recall_curve.png` | Test-set precision-recall curve |
| `confusion_matrix.png` | Test-set confusion matrix |

No model performance numbers are published in this README because the new pipeline has not yet been run against the downloaded dataset. Add measured results only after reproducing the run and checking the saved test metrics.

## Evaluation strategy

Accuracy alone is not sufficient to describe a fraud classifier. The pipeline reports:

- Precision — proportion of flagged transactions that are actually fraud.
- Recall — proportion of fraud cases detected.
- F1-score — harmonic mean of precision and recall.
- Average precision — summary of the precision-recall curve.
- ROC-AUC — ranking performance across false-positive rates.
- Balanced accuracy and confusion matrix.

The validation partition is used for model selection and threshold tuning. The test partition is reserved for the final evaluation to reduce optimistic reporting.

## Run tests

```bash
pytest -q
```

A GitHub Actions workflow runs the test suite on pushes and pull requests to the project branches.

## Limitations and responsible use

- The dataset is balanced; its class proportions do not reflect the prevalence of fraud in many production payment systems.
- Anonymised features limit business interpretation.
- The recorded identifier/target association suggests a potential ordering artefact in the dataset.
- A random stratified split measures performance on this dataset distribution; it does not prove robustness to future time periods or changing fraud patterns.
- The F1-optimal threshold is not necessarily the economically optimal threshold. Real deployments require explicit false-positive and false-negative costs, calibration checks, monitoring, and human oversight.
- This is an educational portfolio project, not a production payment decision system.

## Future work

- Add cost-sensitive threshold selection using documented operational costs.
- Compare time-aware validation strategies if trustworthy timestamps become available.
- Add calibration analysis and drift monitoring.
- Add explainability with permutation importance or SHAP after validating the modelling workflow.
- Package inference as a small API only after the model has been evaluated responsibly.

## Acknowledgements

Dataset: [Nelgiriyewithana — Credit Card Fraud Detection Dataset 2023 on Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023).

---

**Author:** [Saujanya Tripathi](https://github.com/Sadhu-07)

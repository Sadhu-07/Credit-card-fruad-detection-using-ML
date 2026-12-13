# Dataset setup

The raw dataset is intentionally not committed to this repository.

1. Download **Credit Card Fraud Detection Dataset 2023** from Kaggle:
   https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023
2. Accept and follow the dataset publisher's terms on Kaggle.
3. Place the downloaded file here as `data/creditcard_2023.csv`.

Expected target column: `Class` (0 = legitimate, 1 = fraud).
Expected identifier column: `id` (excluded from model features).

The notebook's recorded output reports 568,630 rows and an exactly balanced target (284,315 rows per class). Verify these values against your own downloaded copy before training. The raw file is ignored by Git to avoid committing a large third-party dataset.

Do not upload transaction data containing personal or financial information.
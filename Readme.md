# Asset Allocation Performance Prediction: Trust or Short? 📈📉

This repository contains the code and analysis for the "Trust or Short?" Kaggle challenge, focused on predicting the daily performance sign of systematic asset allocations.

## Challenge Overview

The goal is to predict whether a given asset allocation strategy will yield a **positive return (1)** or a **non-positive return (0)** in the next trading session, based on its historical performance and characteristics over the preceding 20 days. This simulates a common task in quantitative finance: identifying promising trading signals.

* **Data:** Time-series data including 20-day return history (`RET_`), 20-day signed volume history (`SIGNED_VOLUME_`), and average daily turnover (`AVG_DAILY_TURNOVER`).
* **Target:** The sign of the next day's return (`TARGET`).
* **Evaluation Metric:** **Accuracy**.

## Approach Implemented

This project employs a structured approach involving extensive feature engineering followed by model comparison and ensembling:

1.  **Data Preprocessing:**
    * Loading training and test data.
    * Handling missing values using median imputation based on the training set.
    * Converting the target variable into a binary format (1 for positive return, 0 otherwise).

2.  **Feature Engineering:** A significant number of features were created to capture temporal dynamics, market context, risk, and structural patterns:
    * **Window Features:** Average performance and volatility over multiple time windows (3, 5, 10, 15, 20 days).
    * **Market Relative Features:** Performance relative to the average performance of all allocations at a given time step (e.g., `MOMENTUM_SPREAD`, `RELATIVE_MOMENTUM`).
    * **Risk-Adjusted Features:** Sharpe ratio approximations (`SHARPE_APPROX`), volatility-adjusted returns (`VOL_ADJ_RET`), and risk-adjusted trend slopes (`RISK_ADJ_TREND`).
    * **Temporal Structure Features:** Trend slopes over 20 days, momentum ratios (last 5 vs. first 5 days), volatility ratios, sign change counts, positive value ratios, amplitude spreads, and absolute sums for both returns and volumes.
    * **PCA Features:** Principal Component Analysis applied to the 20-day return and volume series to capture underlying factors.
    * **Encoding:** Target Encoding for the `ALLOCATION` category and Cyclic Encoding (sin/cos) for the `TS` (Time Step).

3.  **Exploratory Analysis:** A correlation heatmap was generated to visualize relationships between the engineered features and the target variable.

4.  **Modeling & Validation:**
    * **Validation Strategy:** `GroupKFold` based on the `TS` column was used for cross-validation to prevent temporal data leakage.
    * **Baseline Models:** Several models were trained and evaluated using the CV strategy:
        * Ridge Classifier
        * ElasticNetCV
        * Random Forest Classifier
        * Multilayer Perceptron (MLP) with PyTorch
    * **Stacking Ensemble (Final Model):** A two-layer stacking approach was implemented:
        * *Layer 1:* Ridge Regression, XGBoost Classifier, LightGBM Classifier (trained using OOF predictions).
        * *Layer 2 (Meta-Model):* Logistic Regression trained on the outputs of Layer 1.

5.  **Submission:** The final predictions submitted to Kaggle are generated using the stacking ensemble model.

## Results

* The performance of individual baseline models (Accuracy on CV folds) is printed during the notebook execution.
* The **Stacking Ensemble** demonstrated the most promising performance based on the Out-Of-Fold (OOF) cross-validation accuracy (reported at the end of the modeling section). *[Optional: You can add the specific CV score here, e.g., "achieved a CV accuracy of approximately 0.5385."]*

## How to Run

1.  Clone this repository.
2.  Install the required Python packages:
    ```bash
    pip install -r requirements.txt
    ```
3.  Place the competition data files (`X_train.csv`, `y_train.csv`, `X_test.csv`, `sample_submission.csv`) in the root directory or update the file paths in the notebook.
4.  Run the Jupyter Notebook (`benchmark_submission.ipynb` or your cleaned notebook name). The final submission file (`submission_stacking_final.csv`) will be generated.

## Dependencies

See `requirements.txt` for a list of necessary libraries. Key dependencies include `pandas`, `numpy`, `scikit-learn`, `xgboost`, `lightgbm`, `category-encoders`, and `torch`.
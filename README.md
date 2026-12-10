# Insurance Claim Fraud Detection

## 🚀 Live Demo

**Try the deployed application:**

[Insurance Claim Fraud Detection – Live App](https://insurance-claim-fraud-detection-2djnyyckq62mg3pc2vxara.streamlit.app/)

An end-to-end machine learning project for identifying potentially fraudulent vehicle insurance claims using Random Forest and XGBoost.

The project explores early-stage fraud risk prediction, model explainability, investigation prioritization, threshold optimization and demographic fairness assessment.

## Project Overview

Insurance fraud can result in significant financial losses for insurance providers. This project develops a machine learning pipeline to distinguish potentially fraudulent insurance claims from genuine claims.

The primary objective is to build an early-stage fraud risk prediction system that helps prioritize claims for further human investigation.

**Key objectives**
- Analyse historical insurance claim data.
- Develop and compare machine learning classification models.
- Handle imbalanced target classes.
- Optimize the fraud detection decision threshold.
- Explain model predictions using SHAP.
- Evaluate performance across demographic groups.
- Provide an interactive Streamlit application.

## Dataset

The project uses the Fraud Oracle vehicle insurance claim dataset.

- Original records: 15,420
- Original columns: 33
- Dataset period: 1994–1996
- Cleaned records: 15,419
- Genuine claims: 14,496 (94.01%)
- Fraudulent claims: 923 (5.99%)

The dataset is highly imbalanced, with fraudulent claims representing approximately 6% of observations.

**Dataset setup**

The dataset is not included in this repository.

Download the Fraud Oracle dataset separately and place the original CSV at:

`data/raw/fraud_oracle.csv`

## Data Cleaning and Preprocessing

Implemented in `src/data_cleaning.py`.

Cleaning steps:
1. Load the original dataset.
2. Treat `Age = 0` as missing because it represents an unknown age.
3. Remove the single record containing invalid `MonthClaimed` and `DayOfWeekClaimed` values.
4. Save the cleaned dataset to `data/processed/fraud_cleaned.csv`.

Cleaning results:
- Original records: 15,420
- Cleaned records: 15,419
- Removed records: 1
- Missing Age values after cleaning: 319
- Remaining columns: 33

## Machine Learning Methodology

### Algorithms

The project compares:
- Logistic Regression
- Random Forest
- XGBoost

Random Forest serves as a benchmark model, while XGBoost is used for the tuned early-stage fraud detection model.

### Preprocessing

- Median imputation for numerical features.
- Most-frequent imputation for categorical features.
- Standard scaling for numerical features.
- One-hot encoding for categorical features.
- Class imbalance handling.

### Feature Engineering

An additional feature is created:

`Policy_Vehicle_Combination`

This combines `PolicyType` and `VehicleCategory`.

### Model Training and Optimization

- Stratified training, validation and test split.
- Five-fold stratified cross-validation.
- RandomizedSearchCV for XGBoost hyperparameter tuning.
- Average Precision (PR-AUC) as the primary model selection metric.
- Validation-based decision threshold optimization.

The early-stage model uses a 60/20/20 train-validation-test split.

## Final Model Evaluation

**Selected model:** Tuned Early-stage XGBoost

**Dataset:** Fraud Oracle (1994–1996)

**Test records:** 3,084

**Decision threshold:** 0.33

| Metric | Result |
|---|---:|
| Accuracy | 51.26% |
| Balanced Accuracy | 67.50% |
| Fraud Precision | 9.72% |
| Fraud Recall | 85.95% |
| Fraud F1-score | 17.46% |
| PR-AUC | 15.21% |
| ROC-AUC | 75.28% |
| Specificity | 49.05% |

### Confusion Matrix

| | Predicted Genuine | Predicted Fraud |
|---|---:|---:|
| Actual Genuine | 1,422 | 1,477 |
| Actual Fraud | 26 | 159 |

The selected threshold prioritizes fraud detection recall. Consequently, a substantial number of genuine claims are also flagged.

The model is intended to support investigation prioritization, not make final fraud decisions.

## Model Explainability

SHAP (SHapley Additive exPlanations) is used to understand the contribution of input features to model predictions.

Implemented explainability capabilities include:
- Global feature importance.
- SHAP summary and beeswarm visualization.
- Individual prediction explanations.
- Waterfall visualizations.

The explanations describe model behaviour and should not be interpreted as proof of causation.

## Fairness Assessment

A demographic performance assessment is implemented in `src/fairness_assessment.py`.

Groups are evaluated across:
- Sex
- Age groups
- Marital status

Metrics include:
- Fraud precision.
- Fraud recall / true-positive rate.
- False-positive rate.
- Selection rate.
- Accuracy.

Exact 95% Clopper–Pearson confidence intervals are calculated for precision, recall and false-positive rate.

The assessment identifies differences in model performance across demographic groups. These results are exploratory and do not constitute a fairness certification.

## Additional Analysis

The project also includes:

- Decision threshold stability analysis.
- Business cost evaluation using assumed false-negative and false-positive cost weights.
- Investigation prioritization metrics, including Precision@K, Recall@K and Lift@K.
- Model calibration analysis.
- Risk segmentation.
- Feature availability audit.
- Drift monitoring.
- MLflow experiment tracking.
- Automated tests.

## Streamlit Application

The primary application is the early-stage fraud detection interface.

**Live application:** [Open Insurance Claim Fraud Detection](https://insurance-claim-fraud-detection-2djnyyckq62mg3pc2vxara.streamlit.app/)

Run locally using:

`streamlit run src/app_early_stage.py`

Application capabilities include:
- Individual claim prediction.
- Fraud risk score display.
- Threshold-based investigation flagging.
- SHAP-based prediction explanations.
- Batch claim prediction.

## Project Structure

```text
insurance-claim-fraud-detection/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
│
├── models/
│
├── notebooks/
│
├── reports/
│
├── src/
│   ├── app.py
│   ├── app_early_stage.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── train_model_v2.py
│   ├── train_early_stage.py
│   ├── fairness_assessment.py
│   ├── final_model_evaluation.py
│   ├── batch_prediction_early_stage.py
│   ├── drift_monitoring_early_stage.py
│   └── shap_global_analysis.py
│
├── tests/
│   ├── test_batch_prediction.py
│   └── test_drift_monitoring.py
│
├── reports/
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/codeWithKiru/insurance-claim-fraud-detection.git

cd insurance-claim-fraud-detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Linux / WSL**

```bash
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place the downloaded dataset at:

```text
data/raw/fraud_oracle.csv
```

### 5. Clean the dataset

```bash
python -m src.data_cleaning
```

### 6. Train the early-stage model

```bash
python -m src.train_early_stage
```

This generates the early-stage model and its threshold configuration locally.

### 7. Launch the application

```bash
streamlit run src/app_early_stage.py
```

### 8. Run the automated tests

```bash
python -m pytest -v
```

### 9. Generate final evaluation results

```bash
python -m src.final_model_evaluation
```

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Matplotlib
- MLflow
- SciPy
- Pytest

## Limitations

1. The dataset covers historical insurance claims from 1994–1996 and may not represent current fraud patterns.
2. Feature availability at initial claim submission has not been independently verified for every feature.
3. The model produces a high fraud recall but relatively low fraud precision, resulting in many false-positive flags.
4. Fairness results are exploratory and require further investigation.
5. The model has not been independently validated on a modern external insurance dataset.
6. Business cost results are based on assumed relative cost weights, not actual financial amounts.

## Future Improvements

- Validate using more recent insurance claim datasets.
- Perform temporal validation.
- Investigate and reduce false-positive predictions.
- Further evaluate demographic performance differences.
- Validate feature availability using real claim-processing workflows.
- Evaluate model performance on independent external datasets.

## Author

**Insurance Claim Fraud Detection – Machine Learning Project**

Developed as an end-to-end machine learning portfolio project.

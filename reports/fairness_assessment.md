# Fairness Assessment – Insurance Claim Fraud Detection

## 1. Objective

This assessment examines whether the early-stage XGBoost fraud detection model performs differently across demographic groups.

The evaluation considers:
- Sex
- Age group
- Marital status

The assessment uses the held-out test dataset and the selected decision threshold of **0.33**.

## 2. Evaluation methodology

The following metrics were calculated for each demographic group:

| Metric | Description |
|---|---|
| Selection Rate | Percentage of claims flagged as potentially fraudulent |
| Fraud Precision | Percentage of flagged claims that were actually fraudulent |
| Fraud Recall (TPR) | Percentage of actual fraud cases correctly detected |
| False Positive Rate (FPR) | Percentage of genuine claims incorrectly flagged |
| Accuracy | Percentage of all predictions that were correct |

Exact 95% Clopper–Pearson confidence intervals were calculated for precision, recall and false-positive rate.

- Model: Early-stage XGBoost
- Dataset: Fraud Oracle (1994–1996)
- Test records: 3,084
- Decision threshold: 0.33

## 3. Results

### 3.1 Sex

| Metric | Female | Male |
|---|---:|---:|
| Test claims | 484 | 2,600 |
| Actual fraud cases | 21 | 164 |
| Selection rate | 46.07% | 54.35% |
| Fraud precision | 5.83% | 10.33% |
| Fraud recall | 61.90% | 89.02% |
| False-positive rate | 45.36% | 52.01% |
| Accuracy | 54.96% | 50.58% |

**Observation:** Fraud recall differs by approximately 27 percentage points between the two groups. The model detects a smaller proportion of actual fraud cases among female claims. The false-positive rate is also different.

This difference warrants further investigation.

### 3.2 Age group

| Age group | Claims | Actual fraud | Fraud recall | False-positive rate |
|---|---:|---:|---:|---:|
| Under 25 | 140 | 12 | 75.00% | 54.69% |
| 25–34 | 1,024 | 71 | 91.55% | 52.36% |
| 35–44 | 829 | 47 | 85.11% | 55.24% |
| 45–54 | 561 | 32 | 81.25% | 45.37% |
| 55+ | 467 | 18 | 77.78% | 46.55% |
| Unknown | 63 | 5 | 100.00% | 46.55% |

**Observation:** Detection performance varies across age groups. The Unknown group has only five actual fraud cases, so its 100% recall should not be interpreted as reliable evidence of better performance.

### 3.3 Marital status

| Marital status | Claims | Actual fraud | Fraud recall | False-positive rate |
|---|---:|---:|---:|---:|
| Divorced | 10 | 0 | N/A | 40.00% |
| Married | 2,152 | 138 | 86.23% | 51.29% |
| Single | 913 | 46 | 86.96% | 50.29% |
| Widow | 9 | 1 | 0.00% | 50.00% |

**Observation:** Married and Single groups have broadly similar fraud recall. Divorced and Widow groups have very small sample sizes, making their results highly uncertain.

## 4. Key findings

1. The model exhibits differences in fraud recall and false-positive rates across demographic groups.
2. The largest observed recall difference is between Female and Male claims.
3. Age-based performance also varies across groups.
4. Very small groups produce uncertain estimates and should not be used to draw strong conclusions.
5. These findings identify potential disparities; they do not independently establish discrimination or its cause.

## 5. Limitations

- The dataset is historical and dates from 1994–1996.
- The test dataset contains relatively few fraud cases in some demographic groups.
- Confidence intervals reflect uncertainty in group-level metric estimates, not all sources of model or dataset uncertainty.
- The assessment uses one decision threshold.
- Demographic differences may be influenced by differences in the underlying data, fraud prevalence and feature distributions.
- The assessment does not establish causal relationships.
- The results should not be assumed to represent present-day insurance populations.

## 6. Recommendations

1. Investigate the observed sex-based recall difference.
2. Examine whether differences remain when comparing groups with similar claim characteristics.
3. Review the impact of demographic features on model predictions.
4. Consider evaluating alternative thresholds and their operational consequences.
5. Collect more representative data before drawing conclusions about smaller demographic groups.
6. Repeat the assessment on independent and more recent datasets.
7. Keep human investigators responsible for final claim decisions.

## 7. Conclusion

The fairness assessment identifies measurable differences in the early-stage XGBoost model's performance across demographic groups.

The findings highlight the importance of monitoring group-level recall and false-positive rates alongside overall model performance.

The model should be considered a decision-support tool for prioritising claims for human investigation, not an automated fraud-decision system.

**Output file:** `reports/fairness_assessment.csv`  
**Assessment report:** `reports/fairness_assessment.md`
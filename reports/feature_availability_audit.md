# Feature Availability Audit

## Project
**Insurance Claim Fraud Detection – Early-Stage Prediction**

## 1. Prediction Stage

Initial claim submission.

## 2. Objective

The objective is to predict the likelihood of insurance claim fraud using information potentially available when a customer initially submits an insurance claim.

The model is intended to prioritise claims for further human investigation. It must not automatically reject claims or determine whether fraud has occurred.

## 3. Dataset Information

- Dataset: Vehicle Insurance Claim – Fraud Detection
- Source: Kaggle
- File: `fraud_oracle.csv`
- Original records: 15,420
- Original columns: 33
- Target variable: `FraudFound_P`
- Historical period: 1994–1996

The original Kaggle dataset description states that the dataset contains vehicle attributes, accident details and insurance policy information.

The Kaggle description does not provide a complete official feature-level data dictionary or verified recording timestamps.

## 4. Feature Availability Assessment

The following table documents all 33 original dataset columns.

The classifications are preliminary assessments based on published feature descriptions, the intended prediction stage and the expected availability of the information.

| Feature | Meaning | Preliminary decision | Reason |
|---|---|---|---|
| Month | Month of accident | Retain | Accident date should be known at submission |
| WeekOfMonth | Week of accident month | Retain | Derived from accident date |
| DayOfWeek | Day of accident | Retain | Derived from accident date |
| Make | Vehicle manufacturer | Retain | Vehicle information |
| AccidentArea | Urban or rural accident area | Retain | Accident details |
| DayOfWeekClaimed | Weekday of claim filing | Retain | Known when claim is submitted |
| MonthClaimed | Month of claim filing | Retain | Known when claim is submitted |
| WeekOfMonthClaimed | Week of claim filing | Retain | Known when claim is submitted |
| Sex | Policyholder sex | Retain provisionally | Fairness assessment required |
| MaritalStatus | Policyholder marital status | Retain provisionally | Demographic information; fairness consideration |
| Age | Driver age | Retain provisionally | Age zero requires missing-value treatment |
| Fault | Party responsible for accident | Exclude provisionally | May involve later liability assessment |
| PolicyType | Combined policy classification | Retain provisionally | Policy information; possible redundancy |
| VehicleCategory | Vehicle classification | Retain | Vehicle information |
| VehiclePrice | Estimated vehicle value range | Retain provisionally | Valuation timing needs confirmation |
| RepNumber | Claim-handler or representative identifier | Exclude provisionally | Assignment timing unknown |
| Deductible | Policyholder's deductible amount | Retain | Established through policy information |
| DriverRating | Internal driver rating | Retain provisionally | Rating definition and assignment timing unknown |
| Days_Policy_Accident | Interval involving policy purchase and accident | Retain provisionally | Published definitions require reconciliation |
| Days_Policy_Claim | Interval involving policy purchase and claim filing | Retain provisionally | Published definitions require reconciliation |
| PastNumberOfClaims | Number of previous claims | Retain provisionally | Historical cutoff and recording time need confirmation |
| AgeOfVehicle | Age of vehicle | Retain | Vehicle information |
| AgeOfPolicyHolder | Policyholder age group | Retain provisionally | Likely policy information; recording time unverified |
| PoliceReportFiled | Whether a police report was filed | Exclude provisionally | Filing and recording time unknown |
| WitnessPresent | Whether a witness was present | Exclude provisionally | Information collection time unknown |
| AgentType | Insurance agent or handling agent type | Exclude provisionally | Assignment timing unknown |
| NumberOfSuppliments | Number of supplementary claim items | Exclude provisionally | May contain post-submission information |
| AddressChange_Claim | Address-change information associated with a claim | Retain provisionally | Exact definition and timing are uncertain |
| NumberOfCars | Number of cars associated with the policyholder or policy | Retain provisionally | Exact interpretation needs confirmation |
| Year | Historical accident year | Retain provisionally | Confirm date interpretation and temporal suitability |
| BasePolicy | Basic insurance coverage category | Retain provisionally | Policy information; possible redundancy |
| FraudFound_P | Historical fraud label | Target only | Must never be used as a predictor |
| PolicyNumber | Policy identifier | Exclude from predictors | Identifier without justified generalisable predictive meaning |

**Important:** Retain means the feature is suitable for the current experimental candidate set. It does not mean its availability has been independently verified.

## 5. Detailed Review of Uncertain Features

### 5.1 DriverRating

Published descriptions identify this as an internal driver rating with values from 1 to 4.

However, the exact rating methodology and assignment process have not been established.

**Decision:** Retain provisionally, pending confirmation of when the rating is assigned or updated.

### 5.2 Days_Policy_Accident

Published descriptions provide differing interpretations of this interval.

One interpretation relates it to the time between policy purchase and accident. Another describes the remaining policy period when the accident occurred.

The exact definition must be confirmed against reliable original documentation.

**Decision:** Retain provisionally.

### 5.3 Days_Policy_Claim

Published descriptions also differ in their interpretation of this interval.

One interpretation relates it to the time between policy purchase and claim filing.

The exact calculation method and original recording process remain unverified.

**Decision:** Retain provisionally.

### 5.4 PastNumberOfClaims

Published academic descriptions identify this feature as the number of claims filed before the current incident.

This supports its potential use as historical information.

However, the original data collection process has not been verified to establish the historical cutoff used to calculate the value.

**Decision:** Retain provisionally.

### 5.5 AddressChange_Claim

Published descriptions offer differing interpretations, including the number of address-change requests and the time since an address change.

The precise meaning and recording process have not been confirmed.

**Decision:** Retain provisionally.

### 5.6 AgeOfPolicyHolder

This feature represents the policyholder's age as a categorical age range.

It is different from `Age`, which represents the driver's age numerically.

The two features may contain overlapping information, but they are not necessarily identical.

**Decision:** Retain provisionally.

### 5.7 Fault

This feature identifies the party responsible for the accident.

Although the accident has already occurred at claim submission, responsibility may not have been established until a later investigation.

**Decision:** Exclude provisionally.

### 5.8 PoliceReportFiled

This feature indicates whether a police report was filed.

A report may exist before claim submission, but the original dataset does not establish when the report was filed or when the insurer recorded its status.

**Decision:** Exclude provisionally.

### 5.9 WitnessPresent

This feature indicates whether a witness was present at the accident.

The physical presence of a witness is an accident-related fact. However, the insurer's recorded value may have been collected or updated during claim investigation.

**Decision:** Exclude provisionally.

### 5.10 AgentType

This feature identifies the insurance handling agent type.

The original recording process does not establish whether the agent was assigned before initial claim submission or during later processing.

**Decision:** Exclude provisionally.

### 5.11 NumberOfSuppliments

This feature represents the number of supplementary claim items.

Supplementary information may be added after initial claim submission, making this feature unsuitable for an initial-submission model without further evidence.

**Decision:** Exclude provisionally.

### 5.12 RepNumber

This feature identifies a claim representative or handler.

The timing of representative assignment is unknown. It may also encourage the model to learn representative-specific patterns rather than generalisable claim characteristics.

**Decision:** Exclude provisionally.

## 6. Proposed Early-Stage Feature Set

The current early-stage model uses the following 25 original candidate features.

1. Month
2. WeekOfMonth
3. DayOfWeek
4. Make
5. AccidentArea
6. MonthClaimed
7. DayOfWeekClaimed
8. WeekOfMonthClaimed
9. Sex
10. MaritalStatus
11. Age
12. PolicyType
13. VehicleCategory
14. VehiclePrice
15. Deductible
16. DriverRating
17. Days_Policy_Accident
18. Days_Policy_Claim
19. PastNumberOfClaims
20. AgeOfVehicle
21. AgeOfPolicyHolder
22. AddressChange_Claim
23. NumberOfCars
24. Year
25. BasePolicy

### Engineered feature

`Policy_Vehicle_Combination`

This feature combines:

- `PolicyType`
- `VehicleCategory`

It is created using the following implementation:

```python
df["Policy_Vehicle_Combination"] = (
    df["PolicyType"].astype(str) + "_" +
    df["VehicleCategory"].astype(str)
)
```

It does not introduce a new external data source.

Its availability depends on both original features being available at initial claim submission.

**Total: 26 candidate model inputs.**

## 7. Provisional Exclusions

The following original features are excluded from the early-stage model:

- RepNumber
- NumberOfSuppliments
- Fault
- PoliceReportFiled
- WitnessPresent
- AgentType

Additional exclusions:

- `PolicyNumber`: identifier, not a model predictor.
- `FraudFound_P`: target variable, not a model predictor.

These exclusions are conservative decisions based on the intended prediction point and uncertainty about feature availability.

They should not be restored without supporting evidence.

## 8. Data Leakage Considerations

Data leakage occurs when a model uses information that would not have been available at the intended prediction point.

For this project, the prediction point is initial claim submission.

Potential leakage concerns include:

- Liability information determined after investigation.
- Police report information recorded after submission.
- Witness information collected during claim processing.
- Supplemental claim items added later.
- Claim-handler assignment information.
- Driver ratings or other fields updated during claim processing.

The original dataset does not contain verified event timestamps for individual feature values.

Therefore, the current audit identifies potential leakage risks but does not establish that every uncertain feature is leaked.

## 9. Fairness Considerations

The features `Sex`, `MaritalStatus`, `Age` and `AgeOfPolicyHolder` require additional consideration.

In particular:

- Sex should be evaluated for potential discriminatory effects.
- Marital status may act as a proxy for demographic or socioeconomic differences.
- Age-related features should be assessed for differences in model performance across groups.

A future fairness assessment should examine group-level precision, recall, false-positive rates and false-negative rates.

Statistical differences between groups should be interpreted carefully and should not automatically be treated as evidence of discrimination or causation.

## 10. Data Cleaning Considerations

The original dataset contained 15,420 records.

During cleaning:

- Records with invalid claim-month and claim-weekday values were identified.
- One record with invalid claim-date values was removed.
- `Age = 0` was treated as missing rather than as a genuine age.
- The cleaned dataset contained 15,419 records.
- There were 319 missing age values after cleaning.

The target distribution in the cleaned dataset was:

- Genuine claims: 14,496
- Fraud-labelled claims: 923

The missing age values are handled through the numerical preprocessing pipeline.

## 11. Training Pipeline Consistency Verification

The actual implementation in `src/train_early_stage.py` was reviewed.

The following checks were completed:

| Verification | Result |
|---|---|
| 25 original candidate features present | Verified |
| Engineered feature added | Verified |
| Total 26 candidate inputs | Verified |
| FraudFound_P separated as target | Verified |
| PolicyNumber excluded from predictors | Verified |
| Provisional exclusions not included | Verified |
| Missing-feature validation implemented | Verified |
| Feature engineering implementation reviewed | Verified |

The training script uses:

```python
X = df[EARLY_STAGE_FEATURES].copy()
y = df["FraudFound_P"]
```

This correctly separates the predictor variables from the target.

The preprocessing pipeline uses:

- Median imputation and standardisation for numerical features.
- Most-frequent imputation and one-hot encoding for categorical features.

The feature-engineering implementation matches the documented `Policy_Vehicle_Combination` definition.

**Conclusion:** The documented 26-feature candidate set matches the actual early-stage training implementation.

This code-level consistency check does not independently verify historical feature availability.

## 12. Model Status and Limitations

A separate early-stage model has been trained using the 26 candidate inputs.

The model has been evaluated separately from the full-feature V2 model.

However, the following limitations remain:

1. Original feature-level recording timestamps are unavailable.
2. Some feature definitions have conflicting published interpretations.
3. The historical dataset covers 1994–1996.
4. The model's performance on modern insurance claims is unknown.
5. Fairness assessment is incomplete.
6. Feature redundancy has not been fully evaluated.
7. The early-stage model has not been validated using a genuinely independent modern dataset.

The early-stage model must therefore be considered an experimental claim-prioritisation model, not a validated real-time initial-submission system.

## 13. Next Steps

1. Obtain stronger documentation for uncertain feature definitions.
2. Verify the historical cutoff used by `PastNumberOfClaims`.
3. Clarify the definitions of `Days_Policy_Accident` and `Days_Policy_Claim`.
4. Verify the meaning and timing of `AddressChange_Claim`.
5. Confirm when `DriverRating` is assigned.
6. Investigate feature redundancy involving `Age`, `AgeOfPolicyHolder`, `PolicyType`, `BasePolicy` and `VehicleCategory`.
7. Conduct a fairness assessment.
8. Evaluate the model using temporal or external validation data when available.
9. Reassess model performance after any justified feature changes.

## 14. Final Assessment

The early-stage model has a clearly defined prediction objective, a documented candidate feature set, conservative provisional exclusions and a verified training-pipeline implementation.

However, the original dataset does not provide sufficient evidence to confirm that every included feature was available at initial claim submission.

The current model is suitable for experimental evaluation and educational demonstration of insurance fraud detection techniques.

It should not be represented as a fully validated real-time insurance fraud detection system.

Its predictions should be used only to prioritise claims for human investigation, not to automatically reject claims or establish fraud.
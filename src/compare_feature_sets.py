
import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    RepeatedStratifiedKFold,
    cross_validate
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.feature_engineering import add_engineered_features


# 1. Load cleaned data
df = pd.read_csv("data/processed/fraud_cleaned.csv")

X_baseline = df.drop(columns=["FraudFound_P", "PolicyNumber"])
y = df["FraudFound_P"]

X_baseline["RepNumber"] = X_baseline["RepNumber"].astype(str)

# 2. Create enhanced feature set
X_enhanced = add_engineered_features(X_baseline)

print("Baseline feature count:", X_baseline.shape[1])
print("Enhanced feature count:", X_enhanced.shape[1])


# 3. Configure cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 4. Create a reusable evaluation function
def evaluate_features(X, feature_set_name, cv_splitter=cv):

    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    classifier = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv_splitter,
        scoring="average_precision",
        n_jobs=1,
        return_train_score=False
    )

    print(f"\n{feature_set_name}")
    print("Fold PR-AUC scores:", scores["test_score"].round(4))
    print("Mean PR-AUC:", round(scores["test_score"].mean(), 4))
    print("Standard deviation:", round(scores["test_score"].std(), 4))

    return scores["test_score"].mean(), scores["test_score"].std()



# 5. Individual feature ablation experiment

engineered_feature_names = [
    "Fault_AccidentArea",
    "Policy_Vehicle_Combination",
    "Agent_BasePolicy",
    "ClaimHistory_AddressChange",
    "Accident_Claim_Month_Gap"
]

experiment_results = []

# Evaluate baseline
mean_score, std_score = evaluate_features(
    X_baseline,
    "BASELINE"
)

experiment_results.append({
    "Feature Set": "Baseline",
    "Mean PR-AUC": mean_score,
    "Std PR-AUC": std_score
})

# Evaluate each engineered feature individually
for feature in engineered_feature_names:

    X_experiment = X_baseline.copy()

    X_experiment[feature] = X_enhanced[feature]

    mean_score, std_score = evaluate_features(
        X_experiment,
        f"BASELINE + {feature}"
    )

    experiment_results.append({
        "Feature Set": feature,
        "Mean PR-AUC": mean_score,
        "Std PR-AUC": std_score
    })


# 6. Display comparison
comparison = pd.DataFrame(experiment_results)

comparison = comparison.sort_values(
    by="Mean PR-AUC",
    ascending=False
)

print("\n========== INDIVIDUAL FEATURE ABLATION ==========")
print(comparison.to_string(index=False))

print("\nFeature improvement over baseline:")

baseline_score = comparison.loc[
    comparison["Feature Set"] == "Baseline",
    "Mean PR-AUC"
].iloc[0]

comparison["Improvement"] = (
    comparison["Mean PR-AUC"] - baseline_score
)

print(
    comparison[
        ["Feature Set", "Improvement"]
    ].to_string(index=False)
)


enhanced_mean, enhanced_std = evaluate_features(
    X_enhanced,
    "ENGINEERED FEATURES"
)

# 7. Combined feature experiment

X_combined = X_baseline.copy()

selected_features = [
    "Policy_Vehicle_Combination",
    "Accident_Claim_Month_Gap"
]

for feature in selected_features:
    X_combined[feature] = X_enhanced[feature]

combined_mean, combined_std = evaluate_features(
    X_combined,
    "BASELINE + TWO SELECTED FEATURES"
)

# Compare the three important experiments

baseline_mean = experiment_results[0]["Mean PR-AUC"]

policy_vehicle_mean = next(
    result["Mean PR-AUC"]
    for result in experiment_results
    if result["Feature Set"] == "Policy_Vehicle_Combination"
)

final_comparison = pd.DataFrame({
    "Feature Set": [
        "Baseline",
        "Baseline + Policy_Vehicle_Combination",
        "Baseline + Both Selected Features"
    ],
    "Mean PR-AUC": [
        baseline_mean,
        policy_vehicle_mean,
        combined_mean
    ]
})

print("\n========== COMBINED FEATURE COMPARISON ==========")
print(final_comparison.to_string(index=False))

# 8. Repeated cross-validation for final feature validation

repeated_cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=42
)

X_policy_vehicle = X_baseline.copy()

X_policy_vehicle["Policy_Vehicle_Combination"] = (
    X_enhanced["Policy_Vehicle_Combination"]
)

baseline_mean, baseline_std = evaluate_features(
    X_baseline,
    "REPEATED CV - BASELINE",
    repeated_cv
)

candidate_mean, candidate_std = evaluate_features(
    X_policy_vehicle,
    "REPEATED CV - BASELINE + POLICY VEHICLE",
    repeated_cv
)

print("\n========== REPEATED CV FINAL COMPARISON ==========")
print("Baseline mean PR-AUC:", round(baseline_mean, 4))
print("Candidate mean PR-AUC:", round(candidate_mean, 4))
print("Improvement:", round(candidate_mean - baseline_mean, 4))
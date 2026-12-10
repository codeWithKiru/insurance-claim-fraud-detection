
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from src.feature_engineering import add_engineered_features


# 1. Load dataset
df = pd.read_csv("data/processed/fraud_cleaned.csv")
df = add_engineered_features(df)

X = df.drop(columns=["FraudFound_P", "PolicyNumber"])
y = df["FraudFound_P"]

X["RepNumber"] = X["RepNumber"].astype(str)


# 2. Recreate the original data split
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)


# 3. Load trained model
model = joblib.load("models/fraud_detection_model_v2.pkl")

preprocessor = model.named_steps["preprocessor"]
xgb_model = model.named_steps["classifier"]


# 4. Transform test data using the fitted preprocessor
X_test_transformed = preprocessor.transform(X_test)

# Select a reproducible random sample of 500 test records
rng =  np.random.default_rng(42)

sample_size = min(500, X_test_transformed.shape[0])

sample_indices = rng.choice(
    X_test_transformed.shape[0],
    size=sample_size,
    replace=False
)

X_sample = X_test_transformed[sample_indices]

if hasattr(X_sample, "toarray"):
    X_sample = X_sample.toarray()

feature_names = preprocessor.get_feature_names_out()


# 5. Calculate SHAP values
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_sample)


# 6. Global feature importance
plt.figure(figsize=(10, 8))

shap.summary_plot(
    shap_values,
    X_sample,
    feature_names=feature_names,
    plot_type="bar",
    max_display=20,
    show=False
)

plt.title("Global SHAP Feature Importance")
plt.tight_layout()

plt.savefig(
    "reports/shap_global_importance.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close()


# 7. SHAP Beeswarm plot
plt.figure(figsize=(12, 8))

shap.summary_plot(
    shap_values,
    X_sample,
    feature_names=feature_names,
    max_display=20,
    show=False
)

plt.title("SHAP Beeswarm Plot")
plt.tight_layout()

plt.savefig(
    "reports/shap_beeswarm.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Global SHAP analysis completed!")
print("Saved: reports/shap_global_importance.png")
print("Saved: reports/shap_beeswarm.png")


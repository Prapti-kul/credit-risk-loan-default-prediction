
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

print("\n========== SHAP EXPLAINABILITY ANALYSIS ==========")

# 1. Load the test dataset
test_df = pd.read_csv("data/processed/test.csv")

X_test = test_df.drop(
    columns=["loan_status", "loan_grade"]
)

# 2. Load model and preprocessing pipeline
model = joblib.load(
    "models/random_forest_without_grade.joblib"
)

preprocessor = joblib.load(
    "models/preprocessor_without_grade.joblib"
)

# 3. Transform test data
X_test_processed = preprocessor.transform(X_test)

# 4. Select a sample for SHAP analysis
sample_size = min(500, X_test_processed.shape[0])

X_sample = X_test_processed[:sample_size]

if hasattr(X_sample, "toarray"):
    X_sample = X_sample.toarray()

# 5. Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

X_sample_df = pd.DataFrame(
    X_sample,
    columns=feature_names
)

print("\nRecords selected for SHAP:", sample_size)
print("Features:", len(feature_names))

# 6. Create SHAP explainer
print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_sample_df)

# 7. Extract SHAP values for default class (class 1)
if isinstance(shap_values, list):
    default_shap_values = shap_values[1]

elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
    default_shap_values = shap_values[:, :, 1]

else:
    default_shap_values = shap_values

print("SHAP calculation completed!")

# 8. Calculate mean absolute SHAP importance
mean_shap = np.abs(default_shap_values).mean(axis=0)

shap_importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": mean_shap
})

shap_importance = shap_importance.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

print("\n========== TOP 15 SHAP FEATURES ==========")
print(shap_importance.head(15).to_string(index=False))

# 9. Save SHAP importance
shap_importance.to_csv(
    "reports/shap_feature_importance.csv",
    index=False
)

# 10. Generate SHAP summary plot
plt.figure()

shap.summary_plot(
    default_shap_values,
    X_sample_df,
    show=False,
    max_display=15
)

plt.tight_layout()

plt.savefig(
    "reports/figures/11_shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 11. Generate SHAP bar plot
plt.figure()

shap.summary_plot(
    default_shap_values,
    X_sample_df,
    plot_type="bar",
    show=False,
    max_display=15
)

plt.tight_layout()

plt.savefig(
    "reports/figures/12_shap_bar.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSHAP importance CSV saved!")
print("SHAP charts saved in reports/figures/")

print("\n========== STEP 20 COMPLETED ==========")

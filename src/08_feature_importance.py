
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

print("\n========== FEATURE IMPORTANCE ANALYSIS ==========")

# 1. Load trained model and preprocessor
model = joblib.load("models/random_forest.joblib")
preprocessor = joblib.load("models/preprocessor.joblib")

# 2. Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# 3. Get feature importance values
importance_values = model.feature_importances_

# 4. Create importance DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# 5. Sort by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Important Features:")
print(importance_df.head(15).to_string(index=False))

# 6. Save feature importance results
importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)

# 7. Plot top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest - Top 15 Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig(
    "reports/figures/10_feature_importance.png",
    dpi=300
)

plt.close()

print("\nFeature importance CSV saved!")
print("Chart saved in reports/figures/")

print("\n========== STEP 16 COMPLETED ==========")

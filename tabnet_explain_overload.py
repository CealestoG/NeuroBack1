import pandas as pd
import matplotlib.pyplot as plt
from pytorch_tabnet.tab_model import TabNetClassifier

# 1. Load dataset
df = pd.read_csv("neuro_dataset.csv")
print("Columns in dataset:", df.columns.tolist())

target_col = "cognitive_overload"

X = df.drop(columns=[target_col]).values
y = df[target_col].values

# 2. Load trained TabNet model 
clf = TabNetClassifier()
clf.load_model("tabnet_neuro.zip")

# 3. Predictions
preds = clf.predict(X)
probs = clf.predict_proba(X)

# Show first 10 predictions
results = pd.DataFrame({
    "true_label": y[:10],
    "predicted_label": preds[:10],
    "probability_class0": probs[:10, 0],
    "probability_class1": probs[:10, 1]
})
print(results)

# 4. Feature importances with TabNet
explain_matrix, masks = clf.explain(X)

# Global feature importance = mean over samples
global_importance = masks[0].mean(axis=0)

# Plot global importance
plt.figure(figsize=(10, 6))
plt.barh(df.drop(columns=[target_col]).columns, global_importance)
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Global Feature Importance (TabNet)")
plt.show()

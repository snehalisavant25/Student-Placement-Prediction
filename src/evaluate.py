import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, ConfusionMatrixDisplay, RocCurveDisplay,
)

from preprocess import load_data, split_data

df = load_data()
X_train, X_test, y_train, y_test = split_data(df)

fitted = joblib.load("models/all_models.joblib")
best_name = joblib.load("models/best_model_name.joblib")
print("Best model from training:", best_name)

# 1. Report for every model on the test set
for name, pipe in fitted.items():
    print(f"\n===== {name} =====")
    print(classification_report(
        y_test, pipe.predict(X_test),
        target_names=["Not Placed", "Placed"],
    ))

# 2. Confusion matrix + ROC curve for the best model
best = fitted[best_name]
ConfusionMatrixDisplay.from_estimator(
    best, X_test, y_test, display_labels=["Not Placed", "Placed"]
)
plt.title(f"Confusion Matrix - {best_name}")
plt.savefig("outputs/confusion_matrix.png")
plt.close()

RocCurveDisplay.from_estimator(best, X_test, y_test)
plt.title(f"ROC Curve - {best_name}")
plt.savefig("outputs/roc_curve.png")
plt.close()

# 3. Train vs test accuracy (overfitting check)
print("\nOverfitting check (train vs test accuracy):")
for name, pipe in fitted.items():
    tr = pipe.score(X_train, y_train)
    te = pipe.score(X_test, y_test)
    print(f"{name:20s} train={tr:.3f}  test={te:.3f}  gap={tr - te:.3f}")

# 4. Feature importance (Random Forest)
rf = fitted["Random Forest"]
names = rf.named_steps["preprocess"].get_feature_names_out()
imp = rf.named_steps["model"].feature_importances_
top = sorted(zip(names, imp), key=lambda t: t[1], reverse=True)[:10]
plt.figure(figsize=(8, 5))
plt.barh([t[0] for t in top][::-1], [t[1] for t in top][::-1])
plt.title("Top 10 Features - Random Forest")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png")
plt.close()
print("\nTop features:")
for n, v in top:
    print(f"  {n}: {v:.3f}")

# 5. Misclassified students
wrong = X_test[best.predict(X_test) != y_test].copy()
wrong["actual"] = y_test[wrong.index]
wrong.to_csv("outputs/misclassified.csv", index=False)
print(f"\n{len(wrong)} misclassified students saved to outputs/misclassified.csv")
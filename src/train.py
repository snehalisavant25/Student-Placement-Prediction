import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from preprocess import load_data, split_data, build_preprocessor

df = load_data()
X_train, X_test, y_train, y_test = split_data(df)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

results = []
fitted = {}

for name, model in models.items():
    print(f"Training {name}...")
    pipe = Pipeline([
        ("preprocess", build_preprocessor(X_train)),
        ("model", model),
    ])
    cv = cross_validate(
        pipe, X_train, y_train, cv=5,
        scoring=["accuracy", "precision", "recall", "f1"],
    )
    results.append({
        "Model": name,
        "Accuracy": cv["test_accuracy"].mean(),
        "Precision": cv["test_precision"].mean(),
        "Recall": cv["test_recall"].mean(),
        "F1": cv["test_f1"].mean(),
    })
    pipe.fit(X_train, y_train)
    fitted[name] = pipe

results_df = pd.DataFrame(results).sort_values("F1", ascending=False)
print("\nCross-validation results (training data only):")
print(results_df.round(3).to_string(index=False))
results_df.to_csv("outputs/cv_results.csv", index=False)

joblib.dump(fitted, "models/all_models.joblib")
joblib.dump(results_df.iloc[0]["Model"], "models/best_model_name.joblib")
print("\nBest model by CV F1:", results_df.iloc[0]["Model"])
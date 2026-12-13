import joblib

fitted = joblib.load("models/all_models.joblib")
best_name = joblib.load("models/best_model_name.joblib")

joblib.dump(fitted[best_name], "models/placement_model.joblib")
print("Saved final model:", best_name)
import joblib
import pandas as pd

model = joblib.load("models/placement_model.joblib")

student = pd.DataFrame([{
    "CGPA": 8.2,
    "Internships": 1,
    "Projects": 2,
    "Workshops/Certifications": 1,
    "AptitudeTestScore": 80,
    "SoftSkillsRating": 4.3,
    "ExtracurricularActivities": "Yes",
    "PlacementTraining": "Yes",
    "SSC_Marks": 75,
    "HSC_Marks": 78,
}])

pred = model.predict(student)[0]
prob = model.predict_proba(student)[0][1]
print("Prediction:", "Placed" if pred == 1 else "Not Placed")
print(f"Probability of placement: {prob:.1%}")
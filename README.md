# Student Placement Prediction

Machine learning pipeline that predicts whether a student will be placed,
based on academic and skill data (CGPA, internships, projects, aptitude
score, soft skills, SSC/HSC marks, etc.).

## Dataset
Campus Recruitment CSV (Hugging Face), about 10,000 student records,
10 features, target: PlacementStatus.

## Pipeline
1. `src/explore_data.py` - exploratory data analysis
2. `src/preprocess.py` - cleaning, scaling, encoding, stratified split
3. `src/train.py` - Logistic Regression, Decision Tree, Random Forest (5-fold CV)
4. `src/evaluate.py` - test-set metrics, confusion matrix, ROC, feature importance
5. `src/save_model.py` - saves the final model
6. `src/app.py` - Streamlit web app

## Results (test set)
| Model | Accuracy | Train-test gap |
|---|---|---|
| Logistic Regression | 0.794 | 0.005 |
| Decision Tree | 0.790 | 0.003 |
| Random Forest | 0.791 | 0.209 (overfits) |

Final model: Logistic Regression.

## Run locally
    python -m pip install -r requirements.txt
    python -m streamlit run src/app.py
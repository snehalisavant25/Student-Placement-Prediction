import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

DATA_PATH = "data/placement.csv"
TARGET = "PlacementStatus"


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    # Use plain object dtype for text columns (safer with scikit-learn)
    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].astype(object)
    return df


def split_data(df, test_size=0.2, random_state=42):
    y = (df[TARGET].astype(str).str.strip().str.lower() == "placed").astype(int)
    X = df.drop(columns=[TARGET])
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def build_preprocessor(X):
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])


if __name__ == "__main__":
    df = load_data()
    print("Rows after cleaning:", len(df))
    X_train, X_test, y_train, y_test = split_data(df)
    print("Train:", X_train.shape, "Test:", X_test.shape)
    print("Train class balance:")
    print(y_train.value_counts(normalize=True).round(3))
    print("Test class balance:")
    print(y_test.value_counts(normalize=True).round(3))
    pre = build_preprocessor(X_train)
    out = pre.fit_transform(X_train)
    print("Transformed training shape:", out.shape)
    print("Feature names:", pre.get_feature_names_out().tolist())
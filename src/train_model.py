import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


def train_model(data_path: str, model_path: str) -> None:
    df = pd.read_csv(data_path)

    X = df.drop("Attrition", axis=1)
    y = df["Attrition"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    joblib.dump(model, model_path)
    print("✅ attrition_model.pkl saved")


if __name__ == "__main__":
    train_model(
        data_path="data/features/feature_engineered.csv",
        model_path="models/attrition_model.pkl"
    )

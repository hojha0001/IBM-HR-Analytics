import pandas as pd
import joblib
from sklearn.metrics import classification_report, roc_auc_score


def evaluate_model(data_path: str, model_path: str) -> None:
    df = pd.read_csv(data_path)

    X = df.drop("Attrition", axis=1)
    y = df["Attrition"]

    model = joblib.load(model_path)

    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    print("📊 Classification Report")
    print(classification_report(y, y_pred))
    print("ROC AUC:", roc_auc_score(y, y_prob))

    # Risk scoring
    df["attrition_risk_score"] = y_prob * 100
    df["risk_bucket"] = pd.cut(
        df["attrition_risk_score"],
        bins=[0, 30, 70, 100],
        labels=["Low", "Medium", "High"]
    )

    df.to_csv("reports/hr_risk_scoring.csv", index=False)
    print("✅ hr_risk_scoring.csv created")


if __name__ == "__main__":
    evaluate_model(
        data_path="data/features/feature_engineered.csv",
        model_path="models/attrition_model.pkl"
    )

import pandas as pd
import joblib


def predict_attrition(input_csv: str, model_path: str) -> pd.DataFrame:
    # Load model
    model = joblib.load(model_path)

    # Load data
    df = pd.read_csv(input_csv)

    # 🔴 FIX 1: Drop target column if present
    if "Attrition" in df.columns:
        df = df.drop(columns=["Attrition"])

    # 🔴 FIX 2: Ensure column order matches training
    model_features = model.feature_names_in_
    df = df[model_features]

    # Predict probabilities
    probs = model.predict_proba(df)[:, 1]

    # Add predictions
    df["attrition_probability"] = probs
    df["risk_bucket"] = pd.cut(
        probs,
        bins=[0, 0.3, 0.7, 1.0],
        labels=["Low", "Medium", "High"]
    )

    return df


if __name__ == "__main__":
    predictions = predict_attrition(
        input_csv="data/features/feature_engineered.csv",
        model_path="models/attrition_model.pkl"
    )

    predictions.to_csv("reports/attrition_predictions.csv", index=False)
    print("✅ attrition_predictions.csv created")
   

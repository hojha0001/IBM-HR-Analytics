import pandas as pd


def feature_engineering(input_path: str, output_path: str) -> None:
    df = pd.read_csv(input_path)

    # Identify categorical columns
    cat_cols = df.select_dtypes(include="object").columns

    # One-hot encoding
    df_encoded = pd.get_dummies(
        df,
        columns=cat_cols,
        drop_first=True
    )

    df_encoded.to_csv(output_path, index=False)
    print("✅ feature_engineered.csv created")


if __name__ == "__main__":
    feature_engineering(
        input_path="data/processed/cleaned_hr_data.csv",
        output_path="data/features/feature_engineered.csv"
    )

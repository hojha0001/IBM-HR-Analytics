import pandas as pd


def clean_data(input_path: str, output_path: str) -> None:
    # Load raw data
    df = pd.read_csv(input_path)

    # Drop non-informative columns
    drop_cols = [
        "EmployeeCount",
        "EmployeeNumber",
        "Over18",
        "StandardHours"
    ]
    df.drop(columns=drop_cols, inplace=True)

    # Encode target
    df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})

    # Save cleaned data
    df.to_csv(output_path, index=False)
    print("✅ cleaned_hr_data.csv created")


if __name__ == "__main__":
    clean_data(
        input_path="data/raw/HR_Employee_Attrition.csv",
        output_path="data/processed/cleaned_hr_data.csv"
    )

import pandas as pd

from src.data_loader import PROJECT_ROOT, load_raw_data


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw Telco churn data and return a new DataFrame."""
    df = df.copy()

    # TotalCharges has blank strings, so convert it to a number.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # The blanks belong to customers with tenure 0 (not billed yet), so use 0.
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # customerID is just a label and has no predictive value.
    df = df.drop(columns=["customerID"])

    # Convert the target to numbers: No -> 0, Yes -> 1.
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

    return df


if __name__ == "__main__":
    raw_df = load_raw_data()
    clean_df = clean_data(raw_df)

    output_path = PROJECT_ROOT / "data" / "processed" / "telco_clean.csv"
    clean_df.to_csv(output_path, index=False)

    print("Saved to:", output_path)
    print("Shape:", clean_df.shape)
    print("Total missing values:", clean_df.isnull().sum().sum())
    print(clean_df["Churn"].value_counts())
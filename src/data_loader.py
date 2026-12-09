from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco churn CSV into a DataFrame."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download it from Kaggle and place it in data/raw/."
        )
    return pd.read_csv(path)


if __name__ == "__main__":
    df = load_raw_data()
    print("Shape:", df.shape)
    print(df.head())
    print(df["Churn"].value_counts())
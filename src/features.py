import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Add-on services a customer can subscribe to.
ADDON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "num_addon_services"]
BINARY_FEATURES = ["SeniorCitizen"]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create new columns from existing ones."""
    df = df.copy()
    # Count how many add-on services the customer has ("Yes" values).
    df["num_addon_services"] = (df[ADDON_COLUMNS] == "Yes").sum(axis=1)
    return df


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric columns and one-hot encode categorical columns."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_pipeline(model) -> Pipeline:
    """Full pipeline: add features -> preprocess -> model."""
    return Pipeline(
        steps=[
            ("add_features", FunctionTransformer(add_features)),
            ("preprocess", build_preprocessor()),
            ("model", model),
        ]
    )
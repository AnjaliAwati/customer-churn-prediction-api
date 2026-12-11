import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from xgboost import XGBClassifier

from src.data_cleaning import clean_data
from src.data_loader import load_raw_data
from src.features import build_pipeline

RANDOM_STATE = 42


def get_models(scale_pos_weight: float) -> dict:
    """Return the three models. Each one handles class imbalance."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=4,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        ),
    }


def get_train_test_data():
    """Load, clean and split the data. The split is stratified."""
    df = clean_data(load_raw_data())
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    return train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )


def compare_models(X_train, y_train) -> pd.DataFrame:
    """Compare models using 5-fold cross-validation on the training data."""
    # XGBoost needs the ratio of negative to positive examples.
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["roc_auc", "f1", "precision", "recall"]

    rows = []
    for name, model in get_models(scale_pos_weight).items():
        pipeline = build_pipeline(model)
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
        rows.append(
            {
                "Model": name,
                "ROC-AUC": scores["test_roc_auc"].mean(),
                "F1": scores["test_f1"].mean(),
                "Precision": scores["test_precision"].mean(),
                "Recall": scores["test_recall"].mean(),
            }
        )
        print(f"Finished {name}")

    return pd.DataFrame(rows).set_index("Model").round(3)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_train_test_data()
    print("Train size:", X_train.shape, "| Test size:", X_test.shape)
    print("Churn rate in train:", round(y_train.mean(), 3))
    print("Churn rate in test: ", round(y_test.mean(), 3))
    print()

    results = compare_models(X_train, y_train)
    print()
    print(results)
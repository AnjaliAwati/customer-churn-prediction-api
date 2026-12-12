import joblib
import matplotlib

matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data_loader import PROJECT_ROOT
from src.features import build_pipeline
from src.train import get_models, get_train_test_data

# Chosen from the cross-validation results on the training data (Day 3).
FINAL_MODEL_NAME = "Logistic Regression"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"


def score_model(name, pipeline, X_test, y_test) -> dict:
    """Return test-set metrics for one fitted pipeline."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "ROC-AUC": roc_auc_score(y_test, y_proba),
        "F1": f1_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "Accuracy": accuracy_score(y_test, y_pred),
    }


def save_confusion_matrices(fitted, X_test, y_test):
    fig, axes = plt.subplots(1, len(fitted), figsize=(5 * len(fitted), 4))
    for ax, (name, pipeline) in zip(axes, fitted.items()):
        ConfusionMatrixDisplay.from_estimator(
            pipeline,
            X_test,
            y_test,
            display_labels=["Stayed", "Churned"],
            ax=ax,
            colorbar=False,
        )
        ax.set_title(name)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def save_roc_curves(fitted, X_test, y_test):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pipeline in fitted.items():
        RocCurveDisplay.from_estimator(pipeline, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Random guess")
    ax.set_title("ROC curves (test set)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)


def main():
    X_train, X_test, y_train, y_test = get_train_test_data()
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Train every model on the training set and score it on the test set.
    fitted = {}
    rows = []
    for name, model in get_models(scale_pos_weight).items():
        pipeline = build_pipeline(model)
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
        rows.append(score_model(name, pipeline, X_test, y_test))

    results = pd.DataFrame(rows).set_index("Model").round(3)
    print("Test-set results:")
    print(results)
    results.to_csv(REPORTS_DIR / "test_metrics.csv")

    save_confusion_matrices(fitted, X_test, y_test)
    save_roc_curves(fitted, X_test, y_test)
    print("\nSaved plots to:", FIGURES_DIR)

    # Detailed report for the final model.
    final_pipeline = fitted[FINAL_MODEL_NAME]
    print(f"\nClassification report for {FINAL_MODEL_NAME}:")
    print(
        classification_report(
            y_test, final_pipeline.predict(X_test), target_names=["Stayed", "Churned"]
        )
    )

    # Save the final pipeline and check that it loads and predicts.
    joblib.dump(final_pipeline, MODEL_PATH)
    print("Saved model to:", MODEL_PATH)

    loaded = joblib.load(MODEL_PATH)
    sample = X_test.head(3)
    print("\nReloaded model predictions for 3 test customers:")
    print("Predicted class:", loaded.predict(sample))
    print("Churn probability:", loaded.predict_proba(sample)[:, 1].round(3))
    print("Actual class:   ", y_test.head(3).values)


if __name__ == "__main__":
    main()
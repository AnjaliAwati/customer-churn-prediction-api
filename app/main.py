from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import CustomerData, PredictionResponse
from src.data_loader import PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"

# Holds the loaded model so it is created once, not on every request.
ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once when the server starts.
    ml["pipeline"] = joblib.load(MODEL_PATH)
    yield
    # Runs once when the server stops.
    ml.clear()


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts whether a telecom customer is likely to churn.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    """Check that the API is running and the model is loaded."""
    return {"status": "ok", "model_loaded": "pipeline" in ml}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerData):
    """Predict churn for one customer."""
    pipeline = ml.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    # Turn the validated input into a one-row table, like the training data.
    input_df = pd.DataFrame([customer.model_dump()])

    probability = float(pipeline.predict_proba(input_df)[0, 1])
    predicted_class = int(pipeline.predict(input_df)[0])

    return PredictionResponse(
        prediction="Churn" if predicted_class == 1 else "No Churn",
        churn_probability=round(probability, 4),
    )
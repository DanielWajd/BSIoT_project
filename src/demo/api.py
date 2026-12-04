import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

project_path = Path(__file__).resolve().parents[2]

model_path = project_path/"models"/"best_model.joblib"

model_bundle = joblib.load(model_path)

model = model_bundle["model"]
feature_columns = model_bundle["feature_columns"]

app = FastAPI()

class TrafficData(BaseModel):
    records: list[dict]

@app.get("/")
def home():

    return {
        "message": "Running"
    }

@app.post("/analyze")
def analyze_traffic(data: TrafficData):

    if not data.records:
        raise HTTPException(status_code = 400, detail = "No records!")

    df = pd.DataFrame(data.records)

    missing_columns = [col for col in feature_columns if col not in df.columns]

    if missing_columns:
        raise HTTPException(status_code = 400, detail = {"message": "Missing feature columns", "columns": missing_columns})

    X = df[feature_columns]

    try:
        X = X.apply(pd.to_numeric, errors = "raise")

    except (ValueError, TypeError):
        raise HTTPException(status_code = 400,detail = "No numeric values!")

    if X.isna().any().any():
        raise HTTPException(status_code = 400, detail = "Missing feature values!")

    predictions = model.predict(X)

    results = []

    for i, prediction in enumerate(predictions):

        decision = "benign" if prediction == 0 else "attack"

        results.append({"record_id": i + 1, "prediction": int(prediction), "decision": decision})

    attack_count = sum(result["prediction"] == 1 for result in results)

    return {
        "analyzed_records": len(results),
        "detected_attacks": attack_count,
        "normal_traffic": len(results) - attack_count,
        "results": results
    }

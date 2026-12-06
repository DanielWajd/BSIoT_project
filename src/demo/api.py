import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

project_path = Path(__file__).resolve().parents[2]

binary_model_path = project_path/"models"/"best_model_1.joblib"
multiclass_model_path = project_path/"models"/"best_model_3.joblib"

binary_bundle = joblib.load(binary_model_path)
multiclass_bundle = joblib.load(multiclass_model_path)

binary_bundle = joblib.load(binary_model_path)
multiclass_bundle = joblib.load(multiclass_model_path)

binary_model = binary_bundle["model"]
multiclass_model = multiclass_bundle["model"]

feature_columns = binary_bundle["feature_columns"]
multiclass_features = multiclass_bundle["feature_columns"]

if feature_columns != multiclass_features:
        raise ValueError("Binary and multiclass models use different features!")

app = FastAPI()

class TrafficData(BaseModel):
    records: list[dict]

@app.get("/")
def home():

    return {"message": "Running"}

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

    binary_predictions = binary_model.predict(X)

    results = []

    for i, prediction in enumerate(binary_predictions):

        decision = "benign" if prediction == 0 else "attack"

        results.append({"record_id": i + 1, "prediction": int(prediction), "decision": decision, "attack_type": "not applicable"})

    attack_indices = [i for i, prediction in enumerate(binary_predictions) if prediction == 1]

    if attack_indices:

        attack_records = X.iloc[attack_indices]

        multiclass_predictions = multiclass_model.predict(attack_records)

        for index, attack_type in zip(attack_indices, multiclass_predictions): 
            results[index]["attack_type"] = str(attack_type)

    attack_count = sum(result["prediction"] == 1 for result in results)

    return {"analyzed_records": len(results), "detected_attacks": attack_count, "normal_traffic": len(results) - attack_count, "results": results}

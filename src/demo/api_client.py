import time
import pandas as pd
import requests
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

project_path = Path(__file__).resolve().parents[2]

file_path = project_path/"data"/"demo_api.csv"

output_path = project_path/"results"/"api"

results_path = output_path/"results.csv"
alerts_path = output_path/"alerts.csv"

api_url = "http://127.0.0.1:8000/analyze"


##
def load_data():

    df = pd.read_csv(file_path)

    labels = df["label"].copy() if "label" in df.columns else None
    attack_types = df["attack_type"].copy() if "attack_type" in df.columns else None

    excluded_columns = ["label", "attack_type", "device", "source_file"]

    X = df.drop(columns = excluded_columns, errors = "ignore")

    return X, labels, attack_types

def send_to_api(batch):

    records = batch.to_dict(orient = "records")

    response = requests.post(api_url, json = {"records": records}, timeout = 60)

    response.raise_for_status()

    data = response.json()

    if "results" not in data:
        raise ValueError(f"Error API response: {data}")

    return data["results"]

def save_results(results):
    results_df = pd.DataFrame(results)

    results_df.to_csv(results_path, index = False)

    alerts_df = results_df[results_df["decision"] == "attack"]

    alerts_df.to_csv(alerts_path, index=False)


def analyze_batch(X_batch, labels, attack_types, start_index):

    predictions = send_to_api(X_batch)

    batch_results = []

    for i, prediction in enumerate(predictions):

        record_id = start_index + i

        predicted_label = int(prediction["prediction"])
        predicted_attack_type = prediction["attack_type"]

        result = {"record_id": record_id + 1, "prediction": predicted_label, "decision": prediction["decision"], "attack_type": predicted_attack_type}

        if labels is not None:

            true_label = int(labels.iloc[record_id])

            result["true_label"] = true_label
            result["correct"] = true_label == predicted_label

        if attack_types is not None:

            true_attack_type = attack_types.iloc[record_id]

            result["true_attack_type"] = true_attack_type

            if predicted_label == 1 and labels is not None and true_label == 1:
                result["multiclass_correct"] = (predicted_attack_type == true_attack_type)

        batch_results.append(result)

    return batch_results

def analyze_all(X, labels, attack_types):

    print("\nStarting...")

    all_results = analyze_batch(X, labels, attack_types, start_index = 0)

    save_results(all_results)

    return all_results

def simulate_iot_traffic(X, labels, attack_types):

    print("\nStarting simulation...")
    print(f"Batch size: 10")
    print(f"Interval: 1 second(s)\n")

    all_results = []

    for start in range(0, len(X), 10):
        end = min(start + 10, len(X))

        batch = X.iloc[start:end]

        print(f"Sending records {start} - {end - 1}")

        batch_results = analyze_batch(batch, labels, attack_types, start_index = start)

        all_results.extend(batch_results)

        save_results(all_results)

        attacks = sum(r["decision"] == "attack" for r in batch_results)

        print(f"Processed: {end}/{len(X)} | " f"Attacks detected in batch: {attacks}\n" )

        if end < len(X):
            time.sleep(1)

    return all_results

def evaluate_results(results):

    results_df = pd.DataFrame(results)

    if "true_label" not in results_df.columns:
        print("\nNo labels")
        return

    y_true = results_df["true_label"]
    y_pred = results_df["prediction"]

    print("\nBINARY REPORT:")
    print(classification_report(y_true, y_pred, labels=[0, 1], target_names=["benign", "attack"], zero_division=0))

    print("Binary confusion matrix:")
    print(confusion_matrix(y_true, y_pred))

    if "multiclass_correct" in results_df.columns:

        multiclass_results = results_df.dropna(subset = ["multiclass_correct"])

        if not multiclass_results.empty:

            y_true_multi = multiclass_results["true_attack_type"]
            y_pred_multi = multiclass_results["attack_type"]

            print("\nMULTICLASS REPORT:")
            print(classification_report(y_true_multi, y_pred_multi,zero_division = 0))

            correct = multiclass_results["multiclass_correct"].sum()
            total = len(multiclass_results)

            print(f"Correct attack types: {correct}")
            print(f"Incorrect attack types: {total - correct}")


def main():

    output_path.mkdir(parents=True, exist_ok=True)

    print("Loading data...")

    X, labels, attack_types = load_data()

    print(f"Loaded records: {len(X)}")

    print("\nChoose analysis mode:")
    print("1. Analyze entire CSV")
    print("2. Simulate IoT traffic")

    choice = input("\nChoose option: ").strip()

    if choice == "1":

        results = analyze_all(X, labels, attack_types)

    elif choice == "2":

        results = simulate_iot_traffic(X, labels, attack_types)

    else:
        print("Invalid choice.")
        return

    print("\nAnalysis completed.")

    evaluate_results(results)


if __name__ == "__main__":
    main()
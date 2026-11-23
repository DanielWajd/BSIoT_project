import joblib
import pandas as pd
from pathlib import Path
from datetime import datetime

project_path = Path(__file__).resolve().parents[2]

model_path = project_path/"models"/"best_model.joblib"

output_path = project_path/"results"/"demo"

output_path.mkdir(parents = True, exist_ok = True)

def load_model():

    print("\nLoading model...")

    model_bundle = joblib.load(model_path)

    model = model_bundle["model"]
    feature_columns = model_bundle["feature_columns"]

    print("Model loaded successfully!")

    return model, feature_columns

def analyze_csv(model, feature_columns):

    file_path = input("\nEnter CSV file path (data folder): ").strip().strip('"')

    file_path = Path(file_path)

    if not file_path.is_absolute():
        file_path = project_path/file_path

    if not file_path.exists():
        print("\nSorry, file does not exist!")
        return

    print("\nLoading CSV file...")

    df = pd.read_csv(file_path)

    if df.empty:
        print("\nSorry, CSV file is empty!")
        return

    missing_columns = [col for col in feature_columns if col not in df.columns]

    if missing_columns:
        print("\nSorry, missing feature columns:")
        print(missing_columns)
        return

    X = df[feature_columns]

    print("\nAnalyzing records...")

    predictions = model.predict(X)

    results = pd.DataFrame({
        "record_id": range(1, len(df) + 1),
        "prediction": predictions
    })

    results["decision"] = results["prediction"].map({0: "benign", 1: "attack"})

    alerts = results[results["prediction"] == 1].copy()

    total_records = len(results)

    benign_count = (results["prediction"] == 0).sum()
    attack_count = (results["prediction"] == 1).sum()

    print("\nREPORT\n")
    print(f"Analyzed records:   {total_records}")
    print(f"Normal traffic:     {benign_count}")
    print(f"Detected attacks:   {attack_count}")

    print("\nDetected alerts:")

    if alerts.empty:
        print("No attack traffic detected.")
    else:
        for i, row in alerts.head(15).iterrows():
            print(f"[ALARM] Record {row["record_id"]}: Attack traffic detected!")

        if len(alerts) > 20:
            print(f"and {len(alerts) - 20} more alerts.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    results_path = output_path/f"results_{timestamp}.csv"
    alerts_path = output_path/f"alerts_{timestamp}.csv"

    results.to_csv(results_path, index = False)
    alerts.to_csv(alerts_path, index = False)

    print("\nResults saved:")
    print(results_path)

    print("\nAlerts saved:")
    print(alerts_path)

    print("\nAnalysis completed!")

def show_model_info(feature_columns):

    print("MODEL INFORMATION")

    print("Model: Random Forest")
    print(f"Number of features: {len(feature_columns)}")

    print("\nTarget classes:")
    print("0 - benign")
    print("1 - attack")

def main():

    try:
        model, feature_columns = load_model()

    except Exception as error:
        print(f"\nError while loading model: {error}")
        return

    while True:

        print("DEMONSTRATOR")

        print("1. Analyze CSV file")
        print("2. Model information")
        print("3. Exit")

        choice = input("\nChoose option: ").strip()

        if choice == "1":

            analyze_csv(model, feature_columns)

        elif choice == "2":

            show_model_info(feature_columns)

        elif choice == "3":

            print("\nExiting program...")
            break

        else:

            print("\nInvalid option. Try again.")


if __name__ == "__main__":
    main()

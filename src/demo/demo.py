import joblib
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.metrics import classification_report

project_path = Path(__file__).resolve().parents[2]

binary_model_path = project_path/"models"/"best_model_1.joblib"
multiclass_model_path = project_path/"models"/"best_model_3.joblib"

output_path = project_path/"results"/"demo"

output_path.mkdir(parents = True, exist_ok = True)

def load_model():

    print("\nLoading model...")

    binary_bundle = joblib.load(binary_model_path)
    multiclass_bundle = joblib.load(multiclass_model_path)

    binary_model = binary_bundle["model"]
    binary_features = binary_bundle["feature_columns"]

    multiclass_model = multiclass_bundle["model"]
    multiclass_features = multiclass_bundle["feature_columns"]

    if binary_features != multiclass_features:
        raise ValueError("Binary and multiclass models use different features!")
    
    print("Models loaded successfully!")

    return binary_model, multiclass_model, binary_features

def analyze_csv(binary_model, multiclass_model, feature_columns):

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
    
    if "label" not in df.columns or "attack_type" not in df.columns:
        print("\nError - no label and attack_type")
        return

    y_true_binary = df["label"]
    y_true_multiclass = df["attack_type"]

    missing_columns = [col for col in feature_columns if col not in df.columns]

    if missing_columns:
        print("\nSorry, missing feature columns:")
        print(missing_columns)
        return

    X = df[feature_columns]

    print("\nAnalyzing records...")

    binary_predictions = binary_model.predict(X)

    print("\nBINARY EVALUATION")

    binary_correct = (binary_predictions == y_true_binary).sum()
    binary_incorrect = len(df) - binary_correct

    print(f"Correct predictions:   {binary_correct}")
    print(f"Incorrect predictions: {binary_incorrect}")

    print("\nClassification report:")
    print(classification_report( y_true_binary, binary_predictions, labels=[0, 1], target_names=["benign", "attack"], zero_division = 0 ))

    results = pd.DataFrame({"record_id": range(1, len(df) + 1), "binary_prediction": binary_predictions})

    results["decision"] = results["binary_prediction"].map({0: "benign", 1: "attack"})

    results["attack_type"] = "not applicable"

    attack_mask = results["binary_prediction"] == 1

    if attack_mask.any():

        attack_records = X.loc[attack_mask]

        multiclass_predictions = multiclass_model.predict(attack_records)

        results.loc[attack_mask, "attack_type"] = multiclass_predictions

        true_attack_types = y_true_multiclass.loc[attack_mask]

        multiclass_correct = (multiclass_predictions == true_attack_types.to_numpy()).sum()

        multiclass_incorrect = len(multiclass_predictions) - multiclass_correct

        print("\nMULTICLASS EVALUATION")

        print(f"Attacks classified:    {len(multiclass_predictions)}")
        print(f"Correct predictions:   {multiclass_correct}")
        print(f"Incorrect predictions: {multiclass_incorrect}")

        print("\nClassification report:")
        print(classification_report(true_attack_types, multiclass_predictions, zero_division = 0))

    else:
        print("\nNo attacks detected. Multiclass evaluation skipped.")

    total_records = len(results)

    benign_count = (results["binary_prediction"] == 0).sum()
    attack_count = (results["binary_prediction"] == 1).sum()

    print("\nREPORT\n")
    print(f"Analyzed records:   {total_records}")
    print(f"Normal traffic:     {benign_count}")
    print(f"Detected attacks:   {attack_count}")

    print("\nDetected alerts:")

    alerts = results[attack_mask].copy()

    if alerts.empty:
        print("No attack detected.")

    else:
        for i, row in alerts.head(15).iterrows():
            print(f"[ALARM] Record {row['record_id']}: "f"Attack detected - {row['attack_type']}")

        if len(alerts) > 15:
            print(f"And {len(alerts) - 15} more alerts.")

    if not alerts.empty:
        print("\nATTACK TYPES:")
        print(alerts["attack_type"].value_counts())

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    results_path = output_path / f"results_{timestamp}.csv"
    alerts_path = output_path / f"alerts_{timestamp}.csv"

    results.to_csv(results_path, index=False)
    alerts.to_csv(alerts_path, index=False)

    print("\nAnalysis completed!")

def show_model_info(binary_features, multiclass_model):

    print("\nMODEL INFORMATION")

    print("\nBinary model:")
    print("Target: benign / attack")
    print(f"Number of features: {len(binary_features)}")

    print("\nMulticlass model:")
    print("Target: attack_type")
    print("Classes:")

    for class_name in multiclass_model.classes_:
        print(f"- {class_name}")

def main():

    try:
        binary_model, multiclass_model, feature_columns = load_model()

    except Exception as error:
        print(f"\nError while loading models: {error}")
        return

    while True:

        print("\nDEMONSTRATOR")

        print("1. Analyze CSV file")
        print("2. Model information")
        print("3. Exit")

        choice = input("\nChoose option: ").strip()

        if choice == "1":

            analyze_csv(binary_model, multiclass_model, feature_columns)

        elif choice == "2":

            show_model_info(feature_columns, multiclass_model)

        elif choice == "3":

            print("\nExiting program...")
            break

        else:

            print("\nInvalid option. Try again.")


if __name__ == "__main__":
    main()

import time
import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report)
from resource_monitor import ResourceMonitor


data_path = Path("data/data_cleaned.parquet")

models_dir = Path("models")
models_dir.mkdir(parents = True, exist_ok = True)

monitor = ResourceMonitor(models_dir / "resources_3")
monitor.set_stage("Loading data")

print("Loading data...")

df = pd.read_parquet(data_path)
df = df.reset_index(drop = True)

print("Data loaded!")
print("Number of records:", len(df))

metadata_columns = ["device", "attack_type", "label", "source_file"]

X = df.drop(columns = metadata_columns, errors = "ignore")
X = X.select_dtypes(include = "number").astype("float32")

y = df["attack_type"].astype(str) 

groups = df["device"]

del df

feature_columns = X.columns.tolist()

print("\nNumber of features:", len(feature_columns))
print("Target distribution:")
print(y.value_counts())

monitor.set_stage("Splitting data")

test_split = GroupShuffleSplit(n_splits = 1, test_size = 2, random_state = 42)

train_val_idx, test_idx = next(test_split.split(X, y, groups))

X_train_val = X.iloc[train_val_idx]
y_train_val = y.iloc[train_val_idx]
groups_train_val = groups.iloc[train_val_idx]

validation_split = GroupShuffleSplit(n_splits = 1, test_size = 1,random_state = 42)

train_rel_idx, val_rel_idx = next(validation_split.split(X_train_val, y_train_val, groups_train_val))

train_idx = train_val_idx[train_rel_idx]
val_idx = train_val_idx[val_rel_idx]

X_train = X.iloc[train_idx]
y_train = y.iloc[train_idx]

X_val = X.iloc[val_idx]
y_val = y.iloc[val_idx]

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]

del X 

def show_split_info(name, indices):

    print(f"\n{name}")

    print("Number of records:", len(indices))

    print("Devices:", groups.iloc[indices].unique().tolist())

    print("Class distribution:", y.iloc[indices].value_counts().sort_index().to_dict())

train_classes = set(y_train.unique())

for name, target in [("Train", y_train), ("Validation", y_val), ("Test", y_test)]:

    print(f"\n{name} classes:")
    print(target.value_counts())

    missing_classes = set(target.unique()) - train_classes

    if name != "Train" and missing_classes:
        raise ValueError("Error")
    
models = {

    "Majority Classifier": DummyClassifier(strategy = "most_frequent"),

    "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=300, class_weight="balanced", random_state =42))]),

    "Decision Tree": DecisionTreeClassifier(max_depth=20, min_samples_leaf=2, class_weight = "balanced", random_state = 42),

    "Random Forest": RandomForestClassifier(n_estimators = 100, max_depth = 20, min_samples_leaf = 2, class_weight = "balanced_subsample", n_jobs = -1, random_state = 42)
}


def evaluate_model(model, X_data, y_data):

    start_time = time.perf_counter()

    predictions = model.predict(X_data)

    prediction_time = time.perf_counter() - start_time

    return {
        "accuracy": accuracy_score(y_data, predictions),
        "precision_macro": precision_score( y_data, predictions, average = "macro", zero_division = 0),
        "recall_macro": recall_score(y_data, predictions, average = "macro",zero_division = 0),
        "f1_macro": f1_score(y_data, predictions, average = "macro", zero_division = 0),
        "f1_weighted": f1_score(y_data, predictions, average = "weighted", zero_division = 0), 
        "prediction_time": prediction_time
    }

validation_results = []

trained_models = {}

for name, model in models.items():

    print(f"\nTraining: {name}")

    monitor.set_stage(f"Train + validate: {name}")

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    trained_models[name] = model

    results = evaluate_model(model, X_val, y_val)

    results["model"] = name
    results["training_time"] = training_time

    validation_results.append(results)

    print("Training time:", round(training_time, 2), "seconds")
    #print("Validation F1:", round(results["f1"], 4))

validation_df = pd.DataFrame(validation_results)

validation_df = validation_df[["model", "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "training_time", "prediction_time"]]

validation_df = validation_df.sort_values(by="f1_macro", ascending = False)

print("\n--- VALIDATION RESULTS ---")
print(validation_df.to_string(index=False))

validation_df.to_csv(models_dir / "validation_results_3.csv", index=False)

best_model_name = validation_df.iloc[0]["model"]

print("\nBest model:", best_model_name)

X_train_final = pd.concat([X_train, X_val])
y_train_final = pd.concat([y_train, y_val])

del X_train, X_val # not used after this point

best_model = models[best_model_name]

print("\nRetraining best model on train + validation...")

monitor.set_stage(f"Retrain: {best_model_name}")

start_time = time.perf_counter()

best_model.fit(X_train_final, y_train_final)

final_training_time = time.perf_counter() - start_time

print("Final training time:", round(final_training_time, 2), "seconds")

print("\nFinal test results")

monitor.set_stage("Test evaluation")

test_results = evaluate_model(best_model, X_test, y_test)

for metric, value in test_results.items():

    print(f"{metric}: {value:.4f}")

test_predictions = best_model.predict(X_test)

class_labels = sorted(y_train_final.unique())

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, test_predictions, labels = class_labels))

print("\nClassification Report:")

print(classification_report(y_test, test_predictions, labels = class_labels, target_names = [str(c) for c in class_labels], zero_division = 0))

test_results["model"] = best_model_name
test_results["final_training_time"] = final_training_time

pd.DataFrame([test_results]).to_csv(models_dir / "test_results_3.csv", index = False)

model_bundle = {"model": best_model, "feature_columns": feature_columns, "target": "attack_type", "best_model_name": best_model_name}

joblib.dump(model_bundle, models_dir / "best_model_3.joblib")

print("\nBest model saved successfully!")
print("Model:", best_model_name)

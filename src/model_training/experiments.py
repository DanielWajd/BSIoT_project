"""
Experiments on the binary task (benign vs attack). Every run uses the same Random Forest as train.py,
so differences come from the experiment, not from the model.

E1 split:     random 80/20 vs device split (same test devices as train.py) vs leave-one-device-out
E2 leakage:   device / source file id added as a feature (random vs device split),
              predicting the device from benign traffic features
E3 features:  Kolmogorov-Smirnov ranking (benign vs attack, train set only):
              without top-5, without bottom-15, only top-k; compared with Random Forest importance

Run from the repo root:
    python src/model_training/experiments.py               # full data
    python src/model_training/experiments.py --sample 0.2  # 20% of rows, for a 16 GB laptop
Results: models/experiments/ (or models/experiments_sample_<fraction>/)
"""
import argparse
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from resource_monitor import ResourceMonitor


parser = argparse.ArgumentParser()
parser.add_argument("--sample", type = float, default = 1.0, help = "fraction of rows to use (0-1]")
args = parser.parse_args()

if not 0 < args.sample <= 1:
    raise ValueError("--sample must be in (0, 1]")

data_path = Path("data/data_cleaned.parquet")

out_dir = Path("models") / ("experiments" if args.sample == 1 else f"experiments_sample_{args.sample}")
out_dir.mkdir(parents = True, exist_ok = True)

monitor = ResourceMonitor(out_dir / "resources")
monitor.set_stage("Loading data")

print("Loading data...")

df = pd.read_parquet(data_path)

if args.sample < 1:
    df = df.sample(frac = args.sample, random_state = 42)

df = df.reset_index(drop = True)

metadata_columns = ["device", "attack_type", "label", "source_file"]

X = df.drop(columns = metadata_columns, errors = "ignore")
X = X.select_dtypes(include = "number").astype("float32")

y = df["label"].astype(int)

groups = df["device"].astype(str)

source_file = df["source_file"].astype(str)

del df

feature_columns = X.columns.tolist()

print("Number of records:", len(X))
print("Number of features:", len(feature_columns))


def make_model():

    # same settings as "Random Forest" in train.py
    return RandomForestClassifier(n_estimators = 100, max_depth = 20, min_samples_leaf = 2, class_weight = "balanced_subsample", n_jobs = -1, random_state = 42)


def run(experiment, variant, X_train, y_train, X_test, y_test, **info):

    print(f"\n[{experiment}] {variant}")

    monitor.set_stage(f"{experiment}: {variant}")

    model = make_model()

    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start_time

    start_time = time.perf_counter()
    predictions = model.predict(X_test)
    predict_time = time.perf_counter() - start_time

    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels = [0, 1]).ravel()

    ram = [r["ram_gb"] for r in list(monitor.rows) if r["stage"] == monitor.stage]

    row = {
        "experiment": experiment,
        "variant": variant,
        **info,
        "n_features": X_train.shape[1],
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "f1": f1_score(y_test, predictions, pos_label = 1, zero_division = 0),
        "fpr": fp / (fp + tn) if (fp + tn) > 0 else np.nan,
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "mcc": matthews_corrcoef(y_test, predictions),
        "fp": fp,
        "fn": fn,
        "train_time_s": train_time,
        "predict_time_s": predict_time,
        "model_size_mb": len(pickle.dumps(model)) / 2**20,
        "peak_ram_gb": max(ram) if ram else np.nan,
    }

    print(f"F1: {row['f1']:.4f}  FPR: {row['fpr']:.4f}  MCC: {row['mcc']:.4f}  train: {train_time:.1f} s")

    return row, model


def bar_panel(ax, labels, values, title, errors = None, colors = None, fmt = "%.4f", zoom = False, fontsize = 11):

    values = np.asarray(values, dtype = float)
    errors = np.zeros_like(values) if errors is None else np.asarray(errors, dtype = float)

    # error bars clipped to the metric's range: can't go below 0, and scores (zoom = True) can't go above 1
    upper = np.minimum(errors, 1 - values) if zoom else errors
    bars = ax.bar(list(labels), values, yerr = [np.minimum(errors, values), upper], capsize = 4, color = colors)
    ax.bar_label(bars, fmt = fmt, fontsize = fontsize)
    ax.set_title(title, fontsize = fontsize + 2)
    ax.tick_params(axis = "x", labelsize = fontsize)

    if zoom: # scores are all ~0.99+, zoom in so the differences are visible
        low = np.nanmin(values - errors)
        margin = max((1 - low) * 0.5, 0.001)
        ax.set_ylim(low - margin, 1 + margin * 0.3)
        ax.set_title(f"{title} (zoomed y axis)", fontsize = fontsize + 2)


metrics = ["f1", "fpr", "balanced_accuracy", "mcc"]

all_idx = np.arange(len(y))

random_train, random_test = train_test_split(all_idx, test_size = 0.2, stratify = y, random_state = 42)

# same split as the final test in train.py: train + validation devices vs 2 test devices
device_train, device_test = next(GroupShuffleSplit(n_splits = 1, test_size = 2, random_state = 42).split(X, y, groups))

test_devices = ", ".join(sorted(groups.iloc[device_test].unique()))

print("\nTest devices (device split):", test_devices)


##E1: SPLIT##

e1 = []

row, _ = run("E1", "random 80/20", X.iloc[random_train], y.iloc[random_train], X.iloc[random_test], y.iloc[random_test], test_devices = "all (random rows)")
e1.append(row)
random_row = row

row, baseline_model = run("E1", "device split", X.iloc[device_train], y.iloc[device_train], X.iloc[device_test], y.iloc[device_test], test_devices = test_devices)
e1.append(row)
device_row = row

for device in sorted(groups.unique()):

    test_mask = (groups == device).to_numpy()

    row, _ = run("E1", f"leave-one-device-out: {device}", X[~test_mask], y[~test_mask], X[test_mask], y[test_mask], test_devices = device)
    e1.append(row)

e1_df = pd.DataFrame(e1)

lodo = e1_df[e1_df["variant"].str.startswith("leave-one-device-out")]

for stat in ["mean", "std"]:
    e1_df.loc[len(e1_df)] = {"experiment": "E1", "variant": f"leave-one-device-out {stat}", **lodo[metrics].agg(stat).to_dict()}

e1_df.to_csv(out_dir / "e1_split.csv", index = False)

print("\n--- E1 RESULTS ---")
print(e1_df[["variant"] + metrics].to_string(index = False))

fig, ax = plt.subplots(figsize = (10, 6))
ax.barh(lodo["test_devices"], lodo["fpr"] * 100)
ax.axvline(random_row["fpr"] * 100, color = "tab:green", linestyle = "--", label = f"random 80/20: {random_row['fpr'] * 100:.2f}%")
ax.axvline(device_row["fpr"] * 100, color = "tab:red", linestyle = "--", label = f"device split: {device_row['fpr'] * 100:.2f}%")
ax.set_xlabel("FPR (% of benign traffic flagged as attack)")
ax.set_title("E1: FPR per test device (leave-one-device-out)")
ax.legend()
fig.tight_layout()
fig.savefig(out_dir / "e1_lodo_fpr.png")
plt.close(fig)

lodo_mean = lodo[metrics].mean()
lodo_std = lodo[metrics].std()

split_labels = ["random 80/20", "device split", "leave-one-device-out\n(mean ± std)"]

fig, axes = plt.subplots(1, 3, figsize = (16, 5))

bar_panel(axes[0], split_labels, [random_row["fpr"] * 100, device_row["fpr"] * 100, lodo_mean["fpr"] * 100], "FPR (%), lower is better",
          errors = [0, 0, lodo_std["fpr"] * 100], fmt = "%.2f")

for ax, metric, title in [(axes[1], "mcc", "MCC"), (axes[2], "balanced_accuracy", "Balanced accuracy")]:
    bar_panel(ax, split_labels, [random_row[metric], device_row[metric], lodo_mean[metric]], title, errors = [0, 0, lodo_std[metric]], zoom = True)

fig.suptitle("E1: random split vs split separating devices")
fig.tight_layout()
fig.savefig(out_dir / "e1_split_comparison.png")
plt.close(fig)


##E2: LEAKAGE##

e2 = [{**random_row, "experiment": "E2", "variant": "no ids, random 80/20"},
      {**device_row, "experiment": "E2", "variant": "no ids, device split"}]

leaks = [
    ("device id", pd.get_dummies(groups, prefix = "device", dtype = "float32")),
    ("source file id", source_file.astype("category").cat.codes.astype("float32").rename("source_file_id").to_frame()),
]

for leak_name, leak in leaks:

    X_leak = pd.concat([X, leak], axis = 1)

    for split_name, train_idx, test_idx in [("random 80/20", random_train, random_test), ("device split", device_train, device_test)]:

        row, model = run("E2", f"+ {leak_name}, {split_name}", X_leak.iloc[train_idx], y.iloc[train_idx], X_leak.iloc[test_idx], y.iloc[test_idx])

        # share of the model's decisions that rely on the leaked column(s)
        row["leak_importance"] = model.feature_importances_[-leak.shape[1]:].sum()

        e2.append(row)

    del X_leak

# can the device be recognised from its normal traffic? if yes, features carry a device fingerprint
monitor.set_stage("E2: predict device from benign traffic")

print("\n[E2] predict device from benign traffic")

benign_mask = (y == 0).to_numpy()

X_benign = X[benign_mask]
device_benign = groups[benign_mask]

train_idx, test_idx = train_test_split(np.arange(len(device_benign)), test_size = 0.2, stratify = device_benign, random_state = 42)

device_model = make_model().fit(X_benign.iloc[train_idx], device_benign.iloc[train_idx])
device_predictions = device_model.predict(X_benign.iloc[test_idx])

e2.append({
    "experiment": "E2",
    "variant": "predict device from benign traffic, random 80/20",
    "n_features": X_benign.shape[1],
    "train_rows": len(train_idx),
    "test_rows": len(test_idx),
    "device_accuracy": accuracy_score(device_benign.iloc[test_idx], device_predictions),
    "device_f1_macro": f1_score(device_benign.iloc[test_idx], device_predictions, average = "macro"),
})

print(f"Device accuracy: {e2[-1]['device_accuracy']:.4f}")

del X_benign, device_model

e2_df = pd.DataFrame(e2)
e2_df.to_csv(out_dir / "e2_leakage.csv", index = False)

print("\n--- E2 RESULTS ---")
print(e2_df[["variant"] + metrics + ["leak_importance", "device_accuracy"]].to_string(index = False))

leak_rows = e2_df[e2_df["fpr"].notna()].copy()
leak_rows["split_order"] = np.where(leak_rows["variant"].str.contains("random"), 0, 1)
leak_rows = leak_rows.sort_values("split_order", kind = "stable") # random split bars first, then device split

leak_labels = leak_rows["variant"].str.replace(", ", "\n")
leak_colors = ["tab:gray" if v.startswith("no ids") else "tab:blue" if "device id" in v else "tab:orange" for v in leak_rows["variant"]]

# one file per metric, 6 bars each are unreadable side by side
leak_panels = [
    ("fpr", leak_rows["fpr"] * 100, "FPR (%), lower is better", "%.2f", False),
    ("mcc", leak_rows["mcc"], "MCC", "%.4f", True),
    ("id_importance", leak_rows["leak_importance"].fillna(0) * 100, "Share of model importance on id columns (%)", "%.3f", False),
]

for file_name, values, title, fmt, zoom in leak_panels:

    fig, ax = plt.subplots(figsize = (12, 6))

    bar_panel(ax, leak_labels, values, title, colors = leak_colors, fmt = fmt, zoom = zoom, fontsize = 13)

    fig.suptitle(f"E2: with vs without device / file id (device recognised from benign traffic: {e2_df['device_accuracy'].max():.1%})", fontsize = 13)
    fig.tight_layout()
    fig.savefig(out_dir / f"e2_leakage_{file_name}.png")
    plt.close(fig)


##E3: FEATURES (KOLMOGOROV-SMIRNOV)##

monitor.set_stage("E3: KS test")

print("\n[E3] Kolmogorov-Smirnov test on the train set...")

X_train = X.iloc[device_train]
y_train = y.iloc[device_train]
X_test = X.iloc[device_test]
y_test = y.iloc[device_test]

del X

benign_train = (y_train == 0).to_numpy()

# D statistic, not p-value: with millions of rows every p-value is ~0
ks = pd.DataFrame({
    "feature": feature_columns,
    "ks_d": [ks_2samp(X_train[c].to_numpy()[benign_train], X_train[c].to_numpy()[~benign_train]).statistic for c in feature_columns],
    "rf_importance": baseline_model.feature_importances_, # device split model from E1, same train set and column order
})

parts = ks["feature"].str.extract(r"^(?P<stream>.+)_L(?P<window>[0-9.]+)_(?P<statistic>[a-z]+)$")

if parts.isna().any().any():
    raise ValueError(f"Unexpected feature names: {ks['feature'][parts.isna().any(axis = 1)].tolist()}")

ks = pd.concat([ks, parts], axis = 1).sort_values("ks_d", ascending = False).reset_index(drop = True)
ks["ks_rank"] = ks.index + 1
ks["rf_rank"] = ks["rf_importance"].rank(ascending = False, method = "min").astype(int)

ks.to_csv(out_dir / "e3_ks_ranking.csv", index = False)

ks_by_group = pd.concat([
    ks.groupby(column)["ks_d"].agg(["mean", "max", "count"]).assign(group_type = column)
    for column in ["stream", "window", "statistic"]
])
ks_by_group.to_csv(out_dir / "e3_ks_groups.csv")

print("\nTop 10 features by KS D:")
print(ks.head(10)[["feature", "ks_d", "ks_rank", "rf_rank"]].to_string(index = False))
print("\nBottom 15 features by KS D:")
print(ks.tail(15)[["feature", "ks_d", "ks_rank", "rf_rank"]].to_string(index = False))
print("\nMean KS D per group:")
print(ks_by_group.to_string())
print("\nSpearman correlation KS D vs RF importance:", round(ks["ks_d"].corr(ks["rf_importance"], method = "spearman"), 4))

ranked = ks["feature"].tolist()

variants = [("without top-5 KS", ranked[5:]), ("without bottom-15 KS", ranked[:-15])]
variants += [(f"only top-{k} KS", ranked[:k]) for k in (5, 10, 20, 40)]

e3 = [{**device_row, "experiment": "E3", "variant": f"all {len(ranked)} features"}]

for variant, columns in variants:

    row, _ = run("E3", variant, X_train[columns], y_train, X_test[columns], y_test)
    e3.append(row)

e3_df = pd.DataFrame(e3)
e3_df.to_csv(out_dir / "e3_features.csv", index = False)

print("\n--- E3 RESULTS ---")
print(e3_df[["variant", "n_features"] + metrics + ["train_time_s", "predict_time_s", "model_size_mb"]].to_string(index = False))

top_k = e3_df[e3_df["variant"].str.startswith(("only top", "all"))].sort_values("n_features")

fig, (ax_score, ax_fpr, ax_time) = plt.subplots(1, 3, figsize = (16, 5))

ax_score.plot(top_k["n_features"], top_k["f1"], marker = "o", label = "F1")
ax_score.plot(top_k["n_features"], top_k["mcc"], marker = "o", label = "MCC")
ax_score.set_title("Score")
ax_score.legend()

ax_fpr.plot(top_k["n_features"], top_k["fpr"] * 100, marker = "o", color = "tab:red")
ax_fpr.set_title("FPR (%)")

ax_time.plot(top_k["n_features"], top_k["train_time_s"], marker = "o", label = "training")
ax_time.plot(top_k["n_features"], top_k["predict_time_s"], marker = "o", label = "prediction")
ax_time.set_title("Time (s)")
ax_time.legend()

for ax in (ax_score, ax_fpr, ax_time):
    ax.set_xlabel("Number of features (top-k by KS D)")
    ax.set_xscale("log")
    ax.set_xticks(top_k["n_features"], top_k["n_features"])

fig.tight_layout()
fig.savefig(out_dir / "e3_top_k.png")
plt.close(fig)

# ECDF = exactly what KS compares: D is the largest vertical gap between the two curves
rng = np.random.default_rng(42)

fig, axes = plt.subplots(2, 3, figsize = (16, 9))

for ax, feature in zip(axes.flat, ranked[:3] + ranked[-3:]):

    for label, mask, color in [("benign", benign_train, "tab:blue"), ("attack", ~benign_train, "tab:red")]:

        values = X_train[feature].to_numpy()[mask]
        values = np.sort(rng.choice(values, min(len(values), 100_000), replace = False)) # plotting millions of points is slow, the curve looks the same

        ax.plot(values, np.linspace(0, 1, len(values)), label = label, color = color)

    ax.set_title(f"{feature}\nKS D = {ks.set_index('feature').loc[feature, 'ks_d']:.3f}", fontsize = 10)
    ax.set_xscale("symlog")
    ax.set_ylabel("ECDF")
    ax.legend()

fig.suptitle("Top-3 (upper row) and bottom-3 (lower row) features by KS statistic")
fig.tight_layout()
fig.savefig(out_dir / "e3_ecdf_top_bottom.png")
plt.close(fig)

print("\nAll results saved in:", out_dir)

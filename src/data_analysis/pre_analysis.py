import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

data_path = "data/data_merged.parquet"

plots_dir = Path("src/data_analysis/pre_plots")
plots_dir.mkdir(parents = True, exist_ok = True)

print("Loading data...")

df = pd.read_parquet(data_path)

print("\nData loaded!")

##TEXT ANALYSIS##

print("Number of records: ", len(df))
print("Number of columns: ", len(df.columns))

print("\nData Types:")
print(df.dtypes.value_counts())

print("\nNumber of records per device:")
print(df["device"].value_counts())

print("\nNumber of records per attack type:")
print(df["attack_type"].value_counts())

print("\nClass distribution per device:")
print(df.groupby(["device", "label"]).size().unstack(fill_value = 0))

print("\nClass percentages per device:")
print(df.groupby("device")["label"].value_counts(normalize = True).mul(100).round(2))

print("\nBenign / attack classification:")
print(df["label"].value_counts())

missing = df.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print("\nMissing values: ")
print(missing)

metadata_columns = ["device", "attack_type", "label", "source_file"]

feature_columns = df.drop(columns = metadata_columns, errors = "ignore")
feature_columns = feature_columns.select_dtypes(include = "number").columns.tolist()

print("\nNumber of numeric features:", len(feature_columns))

infinite_counts = np.isinf(df[feature_columns].to_numpy()).sum()
print("\nNumber of infinite values: ", infinite_counts)

duplicate_rows = df.duplicated().sum()
print("\nNumber of completely duplicated rows:", duplicate_rows)

duplicate_groups = df.groupby(feature_columns, dropna = False)["label"].nunique()
conflicting_groups = (duplicate_groups > 1).sum()
print("Number of feature groups with conflicting labels: ", conflicting_groups)

nunique = df.nunique()
constant_features = nunique[nunique <= 1].index.tolist()
print("\nNumber of constant features: ", len(constant_features))

print("\nAttack distribution per device: ")
device_distribution = pd.crosstab(df["device"], df["attack_type"])
print(device_distribution)

##PLOTS##

plt.figure(figsize = (12, 6))
df["label"].value_counts().plot(kind = "bar")
plt.title("Class distribution")
plt.xlabel("Class type")
plt.ylabel("Number of records")
plt.xticks(rotation = 45)
plt.tight_layout()
plt.savefig(plots_dir/"01_class_distribution.png")
plt.close()

plt.figure(figsize = (12, 6))
df["attack_type"].value_counts().plot(kind = "bar")
plt.title("Distribution of attack types")
plt.xlabel("Attack type")
plt.ylabel("Number of records")
plt.xticks(rotation = 45)
plt.tight_layout()
plt.savefig(plots_dir/"02_attack_distribution.png")
plt.close()

plt.figure(figsize = (12, 6))
df["device"].value_counts().plot(kind = "bar")
plt.title("Number of records per device")
plt.xlabel("Device")
plt.ylabel("Number of records")
plt.xticks(rotation = 45)
plt.tight_layout()
plt.savefig(plots_dir/"03_device_distribution.png")
plt.close()

device_data = pd.crosstab(df["device"], df["label"], normalize = "index")
device_data.plot(kind = "bar", figsize=(12, 6))
plt.title("Benign vs Attack per device")
plt.xlabel("Device")
plt.ylabel("Proportion")
plt.legend(["Benign", "Attack"])
plt.xticks(rotation = 45)
plt.tight_layout()
plt.savefig(plots_dir/"04_device_labels.png")
plt.close()

num_cols = feature_columns[:6]
df[num_cols].hist(bins = 50, figsize = (12, 8))
plt.suptitle("Feature distribution")
plt.tight_layout()
plt.savefig(plots_dir/"05_feature_distribution.png")
plt.close()

corr_cols = num_cols
corr = df[corr_cols].corr()
plt.figure(figsize = (8, 6))
sns.heatmap(corr, cmap = "coolwarm")
plt.title("Feature correlation matrix")
plt.tight_layout()
plt.savefig(plots_dir/"06_correlation_matrix.png")
plt.close()

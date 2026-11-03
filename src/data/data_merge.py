import pandas as pd
from pathlib import Path

data_path = Path("data/N-BaIoT")
output_file = "data/data_merged.parquet"

data = []

for file in data_path.rglob("*.csv"):

    if file.stem.lower() == "demonstrate_structure":
        continue

    print("Loading:", file)

    df = pd.read_csv(file)

    device = file.relative_to(data_path).parts[0]

    name = file.stem.lower()
    folders = " ".join(file.parts).lower()

    if "benign" in name:
        attack_type = "benign"

    elif "mirai" in folders:
        attack_type = "mirai_" + name

    elif "gafgyt" in folders:
        attack_type = "gafgyt_" + name

    else:
        raise ValueError(f"Unknown: {file}")

    label = 0 if attack_type == "benign" else 1

    df["device"] = device
    df["attack_type"] = attack_type
    df["label"] = label
    df["source_file"] = str(file.relative_to(data_path))
    
    data.append(df)

result = pd.concat(data, ignore_index=True)

result.to_parquet(output_file, index=False)

print("\nCompleted!")
print("Saved:", output_file)


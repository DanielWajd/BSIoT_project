import pandas as pd

data_path = "data/data_merged.parquet"
output_path = "data/data_cleaned.parquet"

print("Loading data...")

df = pd.read_parquet(data_path)

print("\nData loaded!")

print("Initial number of records: ", len(df))

duplicates = df.duplicated().sum()
print("\nDuplicate records: ", duplicates)

df = df.drop_duplicates(keep = "first")
print("Records removed as duplicates: ", duplicates)

print("Number of records after drop duplicates: ", len(df))

# float32 halves RAM; sklearn trees use float32 internally anyway
float_columns = df.select_dtypes(include = "float64").columns
df[float_columns] = df[float_columns].astype("float32")

df.to_parquet(output_path, index=False)

print("\nCompleted!")
print("Saved:", output_path)
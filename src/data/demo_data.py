import pandas as pd

df = pd.read_parquet("data/data_cleaned.parquet")

benign = df[df["label"] == 0].sample(n = 1893, random_state = 42)
attacks = df[df["label"] == 1].sample(n = 2083, random_state = 42)

demo_data = pd.concat([benign, attacks])
demo_data = demo_data.sample(frac = 1, random_state = 42)

demo_data = demo_data.drop(columns = ["device", "source_file"], errors = "ignore")

demo_data.to_csv("data/demo_data.csv", index = False)

print("Created!")

import glob
import pandas as pd

files = sorted(glob.glob("data/raw/*.csv"))
print("Files found:", files)

df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

print("Combined shape:", df.shape)
print("Columns:", df.columns.tolist())

df.to_csv("data/placement.csv", index=False)
print("Saved data/placement.csv")
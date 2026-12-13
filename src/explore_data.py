import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("data/placement.csv")

print("First five records:")
print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nColumn information:")
data.info()

print("\nMissing values:")
print(data.isnull().sum())

print("\nDuplicate records:")
print(data.duplicated().sum())

print("\nStatistical information:")
print(data.describe())

print("\nPlacement distribution:")
print(data["PlacementStatus"].value_counts())

sns.countplot(data=data, x="PlacementStatus")
plt.title("Student Placement Distribution")
plt.savefig("outputs/placement_distribution.png")
plt.show()
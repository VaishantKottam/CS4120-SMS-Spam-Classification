import pandas as pd

df = pd.read_csv("SMSSpamCollection", sep="\t",
                 names=["label", "message"])

print("First 5 examples:")
print(df.head())

print("\nDataset size:")
print(df.shape)

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())
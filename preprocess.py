import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("SMSSpamCollection", sep="\t",
                 names=["label", "message"])

# Normalize text
df["message"] = df["message"].str.lower()
df["message"] = df["message"].str.split().str.join(" ")

# Remove messages with conflicting labels
conflicts = df.groupby("message")["label"].transform("nunique")
df = df[conflicts == 1]

# Remove duplicate messages
df = df.drop_duplicates(subset=["message"])

# Convert labels to numbers
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Split into training, validation and test sets
train, temp = train_test_split(
    df, test_size=0.2, random_state=42,
    stratify=df["label"]
)

dev, test = train_test_split(
    temp, test_size=0.5, random_state=42,
    stratify=temp["label"]
)

# Save the datasets
train.to_csv("train.csv", index=False)
dev.to_csv("dev.csv", index=False)
test.to_csv("test.csv", index=False)

print("Cleaned dataset:", len(df))
print("Training size:", len(train))
print("Validation size:", len(dev))
print("Test size:", len(test))
print("\nClass distribution:")
print(df["label"].value_counts())
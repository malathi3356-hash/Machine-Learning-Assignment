import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# Q1: Titanic dataset preprocessing
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print("Q1: DATA PREPROCESSING")
print("\nORIGINAL DATASET")
print(df.head())
print("\nDataset dimensions:", df.shape)
print("\nAttribute information:")
df.info()

print("\nMissing values before preprocessing:")
print(df.isnull().sum())
missing_before = int(df.isnull().sum().sum())
print("Total missing values:", missing_before)

print("\nDuplicate records:", df.duplicated().sum())
print("\nCategorical attributes:")
print(df.select_dtypes(include=["object", "str"]).columns.tolist())

print("\nChecking data inconsistencies:")
print("Negative ages:", int((df["Age"].dropna() < 0).sum()))
print("Negative fares:", int((df["Fare"].dropna() < 0).sum()))

# Remove exact duplicates before dropping columns
df = df.drop_duplicates().copy()

# Fill missing numerical values with medians and categorical value with mode
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop columns not used for this example
df = df.drop(columns=["Cabin", "Name", "Ticket", "PassengerId"])

# Encode categorical variables
df = pd.get_dummies(df, columns=["Sex", "Embarked"], drop_first=True, dtype=int)

# Scale Age and Fare to the range 0 to 1
scaler = MinMaxScaler()
df[["Age", "Fare"]] = scaler.fit_transform(df[["Age", "Fare"]])

print("\nNUMPY OPERATIONS")
arr = df.select_dtypes(include=np.number).to_numpy()
print("1. Mean:", np.mean(arr))
print("2. Median:", np.median(arr))
print("3. Standard deviation:", np.std(arr))
print("4. Minimum:", np.min(arr))
print("5. Maximum:", np.max(arr))
print("6. Array shape:", np.shape(arr))
print("7. Unique survival labels:", np.unique(df["Survived"]))

missing_after = int(df.isnull().sum().sum())
print("\nPREPROCESSED DATASET")
print(df.head())
print("\nFinal dimensions:", df.shape)
print("\nMissing values after preprocessing:")
print(df.isnull().sum())
print("Total missing values after preprocessing:", missing_after)

plt.figure(figsize=(7, 5))
plt.bar(["Before preprocessing", "After preprocessing"],
        [missing_before, missing_after])
plt.ylabel("Number of missing values")
plt.title("Missing Values Before and After Preprocessing")
plt.tight_layout()
plt.savefig("Q1_Missing_Values.png", dpi=150)
plt.show()

df.to_csv("Titanic_Cleaned.csv", index=False)
print("\nProcessed dataset saved as Titanic_Cleaned.csv")
print("Graph saved as Q1_Missing_Values.png")
print("Q1 completed successfully.")

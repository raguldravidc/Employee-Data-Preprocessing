import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# 1. Load the dataset
df = pd.read_csv(r"C:\Users\91944\Documents\employee_data.csv")
print("ORIGINAL DATASET")
print(df.head())
print("\nShape:", df.shape)

# 2. Inspect the dataset
print("\nDATASET INFORMATION")
print(df.info())

print("\nSTATISTICAL SUMMARY")
print(df.describe())

print("\nCOLUMN NAMES")
print(df.columns)

# 3. Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 4. Handle missing numerical values
num_cols = ["Age", "Experience", "Monthly_Salary", "Performance_Score"]

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# 5. Handle missing categorical values
df["Overtime"] = df["Overtime"].fillna(df["Overtime"].mode()[0])

print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum())

# 6. Feature selection
features = [
    "Age",
    "Gender",
    "Department",
    "Education",
    "Experience",
    "Monthly_Salary",
    "Performance_Score",
    "Overtime"
]

X = df[features].copy()
y = df["Promoted"]

print("\nSELECTED FEATURES")
print(X.head())

# 7. Encode categorical variables
categorical_cols = [
    "Gender",
    "Department",
    "Education",
    "Overtime"
]

X = pd.get_dummies(
    X,
    columns=categorical_cols,
    drop_first=True,
    dtype=int
)

print("\nAFTER CATEGORICAL ENCODING")
print(X.head())

# 8. Normalize numerical features
scale_cols = [
    "Age",
    "Experience",
    "Monthly_Salary",
    "Performance_Score"
]

scaler = MinMaxScaler()
X[scale_cols] = scaler.fit_transform(X[scale_cols])

print("\nAFTER NORMALIZATION")
print(X.head())

# 9. Exploratory Data Analysis

# Average salary by department
avg_salary = df.groupby("Department")["Monthly_Salary"].mean()

print("\nAVERAGE SALARY BY DEPARTMENT")
print(avg_salary)

# Average performance by department
avg_performance = df.groupby("Department")["Performance_Score"].mean()

print("\nAVERAGE PERFORMANCE BY DEPARTMENT")
print(avg_performance)

# 10. Salary by Department graph
plt.figure(figsize=(7, 5))
avg_salary.plot(kind="bar")
plt.title("Average Monthly Salary by Department")
plt.xlabel("Department")
plt.ylabel("Average Salary")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 11. Performance distribution
plt.figure(figsize=(7, 5))
plt.hist(df["Performance_Score"], bins=6)
plt.title("Performance Score Distribution")
plt.xlabel("Performance Score")
plt.ylabel("Number of Employees")
plt.tight_layout()
plt.show()

# 12. Experience vs Salary
plt.figure(figsize=(7, 5))
plt.scatter(df["Experience"], df["Monthly_Salary"])
plt.title("Experience vs Monthly Salary")
plt.xlabel("Experience (Years)")
plt.ylabel("Monthly Salary")
plt.tight_layout()
plt.show()

# 13. Promotion count
promotion_count = df["Promoted"].value_counts()

print("\nPROMOTION COUNT")
print(promotion_count)

plt.figure(figsize=(6, 5))
promotion_count.plot(kind="bar")
plt.title("Employee Promotion Status")
plt.xlabel("Promoted")
plt.ylabel("Number of Employees")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 14. Final processed dataset
final_df = X.copy()
final_df["Promoted"] = y.map({"No": 0, "Yes": 1})

print("\nFINAL PREPROCESSED DATASET")
print(final_df.head())

print("\nFINAL DATASET SHAPE:", final_df.shape)

# 15. Save the processed dataset
final_df.to_csv("employee_data_preprocessed.csv", index=False)

print("\nPreprocessed dataset saved as employee_data_preprocessed.csv")

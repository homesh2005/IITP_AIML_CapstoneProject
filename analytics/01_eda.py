import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

df = sns.load_dataset("titanic")

df.to_csv("analytics/titanic.csv", index=False)

print("=" * 50)
print("Dataset Information")
print("=" * 50)

print(df.info())

print("\n")

print("=" * 50)
print("Dataset Shape")
print("=" * 50)

print(df.shape)

print("\n")

print("=" * 50)
print("Statistical Summary")
print("=" * 50)

print(df.describe())

print("\n")

print("=" * 50)
print("Missing Values Percentage")
print("=" * 50)

missing = (df.isnull().sum() / len(df)) * 100
missing = missing[missing > 0]

print(missing)

# ==========================
# Handle Missing Values
# ==========================

print("\n")
print("=" * 50)
print("Handling Missing Values")
print("=" * 50)

df = df.dropna(subset=["embarked", "embark_town"])

df["age"] = df["age"].fillna(df["age"].median())

df = df.drop(columns=["deck"])

print("\nMissing Values After Cleaning")
print(df.isnull().sum())

print("\n")

print("=" * 50)
print("New Dataset Shape")
print("=" * 50)

print(df.shape)


import matplotlib.pyplot as plt

# ============================================
# Univariate Analysis
# ============================================

print("\n" + "=" * 50)
print("Univariate Analysis")
print("=" * 50)


plt.figure(figsize=(6,4))
plt.hist(df["age"], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.savefig("analytics/age_histogram.png")
plt.show()


plt.figure(figsize=(6,4))
plt.boxplot(df["age"])
plt.title("Age Box Plot")
plt.savefig("analytics/age_boxplot.png")
plt.show()


plt.figure(figsize=(6,4))
plt.hist(df["fare"], bins=20)
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Frequency")
plt.savefig("analytics/fare_histogram.png")
plt.show()


plt.figure(figsize=(6,4))
plt.boxplot(df["fare"])
plt.title("Fare Box Plot")
plt.savefig("analytics/fare_boxplot.png")
plt.show()

# -----------------------------
# IQR Outliers - Age
# -----------------------------
Q1 = df["age"].quantile(0.25)
Q3 = df["age"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

age_outliers = df[(df["age"] < lower) | (df["age"] > upper)]

print("\nAge Outliers:", len(age_outliers))

# -----------------------------
# IQR Outliers - Fare
# -----------------------------
Q1 = df["fare"].quantile(0.25)
Q3 = df["fare"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

fare_outliers = df[(df["fare"] < lower) | (df["fare"] > upper)]

print("Fare Outliers:", len(fare_outliers))

# -----------------------------
# Mean Median Mode
# -----------------------------
print("\nFare Mean:", df["fare"].mean())
print("Fare Median:", df["fare"].median())
print("Fare Mode:", df["fare"].mode()[0])

# -----------------------------
# Skewness
# -----------------------------
mean = df["fare"].mean()
median = df["fare"].median()
mode = df["fare"].mode()[0]

if mean > median > mode:
    print("\nFare Distribution: Right Skewed")
elif mean < median < mode:
    print("\nFare Distribution: Left Skewed")
else:
    print("\nFare Distribution: Approximately Symmetric")


# ============================================
# Bivariate Analysis
# ============================================

print("\n" + "=" * 50)
print("Bivariate Analysis")
print("=" * 50)


print("\nSurvival Rate by Sex")

male_survival = (
    (df["sex"] == "male") & (df["survived"] == 1)
).sum() / (df["sex"] == "male").sum()

female_survival = (
    (df["sex"] == "female") & (df["survived"] == 1)
).sum() / (df["sex"] == "female").sum()

print("Male :", round(male_survival * 100, 2), "%")
print("Female :", round(female_survival * 100, 2), "%")



print("\nSurvival Rate by Passenger Class")

for p in [1, 2, 3]:
    rate = (
        ((df["pclass"] == p) & (df["survived"] == 1)).sum()
        / (df["pclass"] == p).sum()
    )
    print(f"Class {p}: {round(rate*100,2)} %")


print("\nSurvival Rate by Sex and Passenger Class")

for gender in ["male", "female"]:
    for p in [1, 2, 3]:
        total = ((df["sex"] == gender) & (df["pclass"] == p)).sum()

        survived = (
            (df["sex"] == gender)
            & (df["pclass"] == p)
            & (df["survived"] == 1)
        ).sum()

        rate = survived / total

        print(f"{gender.capitalize()} - Class {p}: {round(rate*100,2)} %")


print("\nCorrelation Matrix")

corr = df[
    ["survived", "pclass", "age", "sibsp", "parch", "fare"]
].corr()

print(corr)


plt.figure(figsize=(8,6))

sns.heatmap(corr,
            annot=True,
            cmap="coolwarm")

plt.title("Correlation Heatmap")

plt.savefig("analytics/correlation_heatmap.png")

plt.show()


# ============================================
# Multivariate Data Story
# ============================================

print("\n" + "=" * 50)
print("Multivariate Data Story")
print("=" * 50)


plt.figure(figsize=(6,4))
sns.countplot(x="survived", data=df)
plt.title("Survival Count")
plt.savefig("analytics/chart1_survival_count.png")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x="sex", hue="survived", data=df)
plt.title("Survival by Gender")
plt.savefig("analytics/chart2_survival_gender.png")
plt.show()


plt.figure(figsize=(6,4))
sns.countplot(x="pclass", hue="survived", data=df)
plt.title("Survival by Passenger Class")
plt.savefig("analytics/chart3_survival_class.png")
plt.show()


plt.figure(figsize=(7,5))
sns.scatterplot(x="age", y="fare", hue="survived", data=df)
plt.title("Fare vs Age by Survival")
plt.savefig("analytics/chart4_fare_age.png")
plt.show()

print("\nFour Multivariate Charts Created Successfully.")


# ==================================================
# Standardization (Z-Score)
# ==================================================

print("\n")
print("=" * 50)
print("Standardization using Z-Score")
print("=" * 50)

# Before Standardization
print("\nBefore Standardization")

print("Age Mean :", round(df["age"].mean(), 2))
print("Age Std  :", round(df["age"].std(), 2))

print("Fare Mean:", round(df["fare"].mean(), 2))
print("Fare Std :", round(df["fare"].std(), 2))

# Standardize Age and Fare
scaler = StandardScaler()

df[["age", "fare"]] = scaler.fit_transform(df[["age", "fare"]])

# After Standardization
print("\nAfter Standardization")

print("Age Mean :", round(df["age"].mean(), 2))
print("Age Std  :", round(df["age"].std(), 2))

print("Fare Mean:", round(df["fare"].mean(), 2))
print("Fare Std :", round(df["fare"].std(), 2))
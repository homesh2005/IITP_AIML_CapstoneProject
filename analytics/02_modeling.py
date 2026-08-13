import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)

from imblearn.over_sampling import SMOTE

from sklearn.model_selection import GridSearchCV

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import joblib

print("=" * 50)
print("Titanic Predictive Modeling")
print("=" * 50)

df = pd.read_csv("analytics/titanic.csv")

df = df.drop(columns=["deck"])

X = df.drop(columns=["survived", "alive", "class"])
y = df["survived"]

numeric_features = [
    "age",
    "fare",
    "sibsp",
    "parch",
    "pclass"
]


categorical_features = [
    "sex",
    "embarked",
    "who",
    "embark_town"
]


numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print("\nTrain Shape :", X_train.shape)
print("Test Shape  :", X_test.shape)

print("\nClass Distribution")
print(y.value_counts(normalize=True) * 100)


from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier

import matplotlib.pyplot as plt

# ==============================
# Logistic Regression
# ==============================

logistic_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])

logistic_pipeline.fit(X_train, y_train)

print("\nLogistic Regression Model Trained Successfully.")

# ==============================
# Decision Tree
# ==============================

tree_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(random_state=42))
])

tree_pipeline.fit(X_train, y_train)

print("Decision Tree Model Trained Successfully.")

# ==============================
# Random Forest
# ==============================

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

rf_pipeline.fit(X_train, y_train)

print("Random Forest Model Trained Successfully.")

# ==============================
# Decision Tree Visualization
# ==============================

X_train_processed = preprocessor.fit_transform(X_train)

feature_names = preprocessor.get_feature_names_out()

plt.figure(figsize=(20,10))

plot_tree(
    tree_pipeline.named_steps["model"],
    feature_names=feature_names,
    class_names=["Not Survived", "Survived"],
    filled=True,
    fontsize=7
)

plt.title("Decision Tree")

plt.savefig("analytics/decision_tree.png")

plt.show()


# ============================================
# Model Evaluation
# ============================================

models = {
    "Logistic Regression": logistic_pipeline,
    "Decision Tree": tree_pipeline,
    "Random Forest": rf_pipeline
}

results = []

for name, model in models.items():

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    auc = roc_auc_score(
        y_test,
        model.predict_proba(X_test)[:, 1]
    )

    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1,
        auc
    ])

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC AUC  :", round(auc, 4))

   
    cm = confusion_matrix(y_test, predictions)

    ConfusionMatrixDisplay(cm).plot()

    plt.title(name + " Confusion Matrix")

    plt.savefig(
        "analytics/" + name.replace(" ", "_") + "_confusion_matrix.png"
    )

    plt.show()


results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC"
    ]
)

print("\n")
print("=" * 50)
print("Model Comparison")
print("=" * 50)

print(results_df)


# ============================================
# SMOTE - Handle Class Imbalance
# ============================================

print("\n" + "=" * 50)
print("Applying SMOTE")
print("=" * 50)

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)


smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_processed,
    y_train
)

print("\nBefore SMOTE")
print(y_train.value_counts())

print("\nAfter SMOTE")
print(pd.Series(y_train_smote).value_counts())


# ==================================================
# Hyperparameter Tuning using GridSearchCV
# ==================================================

print("\n" + "=" * 50)
print("GridSearchCV - Random Forest")
print("=" * 50)

param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5]
}


grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)


grid_search.fit(X_train_smote, y_train_smote)

print("\nBest Parameters")
print(grid_search.best_params_)

print("\nBest Cross Validation Accuracy")
print(round(grid_search.best_score_, 4))


# ==================================================
# Linear Regression
# ==================================================

print("\n" + "=" * 50)
print("Linear Regression")
print("=" * 50)


linear_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

predictions = linear_pipeline.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Mean Absolute Error :", round(mae, 4))
print("Mean Squared Error  :", round(mse, 4))
print("R2 Score            :", round(r2, 4))


# ==================================================
# Save and Load Model using Joblib
# ==================================================

print("\n" + "=" * 50)
print("Saving Model")
print("=" * 50)

joblib.dump(rf_pipeline, "analytics/random_forest_model.pkl")

print("Model saved successfully!")

loaded_model = joblib.load("analytics/random_forest_model.pkl")

print("Model loaded successfully!")

sample_prediction = loaded_model.predict(X_test.iloc[[0]])

print("Sample Prediction:", sample_prediction[0])
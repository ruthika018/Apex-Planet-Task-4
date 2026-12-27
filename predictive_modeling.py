import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Load sample dataset
df = pd.read_csv("data/processed/task4_sample_data.csv")

# REGRESSION MODELS
X = df[["advertising", "quantity", "price"]]
y = df["sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Linear Regression
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
linear_predictions = linear_model.predict(X_test)

print("LINEAR REGRESSION")
print("R2 Score:", r2_score(y_test, linear_predictions))
print("MAE:", mean_absolute_error(y_test, linear_predictions))
print("RMSE:", mean_squared_error(y_test, linear_predictions) ** 0.5)

# Decision Tree Regression
tree_model = DecisionTreeRegressor(random_state=42)
tree_model.fit(X_train, y_train)
tree_predictions = tree_model.predict(X_test)

print("\nDECISION TREE REGRESSION")
print("R2 Score:", r2_score(y_test, tree_predictions))
print("MAE:", mean_absolute_error(y_test, tree_predictions))
print("RMSE:", mean_squared_error(y_test, tree_predictions) ** 0.5)

print("\nFeature Importance:")
print(pd.Series(tree_model.feature_importances_, index=X.columns))

# CLASSIFICATION MODELS
df["sales_category"] = (
    df["sales"] >= df["sales"].median()
).astype(int)

y_class = df["sales_category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_class,
    test_size=0.25,
    random_state=42,
    stratify=y_class
)

# Logistic Regression
logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_test)
logistic_probabilities = logistic_model.predict_proba(X_test)[:, 1]

print("\nLOGISTIC REGRESSION")
print("Accuracy:", accuracy_score(y_test, logistic_predictions))
print("Precision:", precision_score(y_test, logistic_predictions))
print("Recall:", recall_score(y_test, logistic_predictions))
print("F1 Score:", f1_score(y_test, logistic_predictions))
print("ROC-AUC:", roc_auc_score(y_test, logistic_probabilities))

# Decision Tree Classification
classifier = DecisionTreeClassifier(random_state=42)
classifier.fit(X_train, y_train)

tree_class_predictions = classifier.predict(X_test)

print("\nDECISION TREE CLASSIFICATION")
print("Accuracy:", accuracy_score(y_test, tree_class_predictions))
print("Precision:", precision_score(y_test, tree_class_predictions))
print("Recall:", recall_score(y_test, tree_class_predictions))
print("F1 Score:", f1_score(y_test, tree_class_predictions))

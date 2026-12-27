import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Task 4 dataset
df = pd.read_csv("data/processed/task4_sample_data.csv")

# Features and target
X = df[["advertising", "quantity", "price"]]
y = df["sales"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Linear Regression
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

print("Linear Regression Results")
print("R2 Score:", r2_score(y_test, linear_predictions))
print("MAE:", mean_absolute_error(y_test, linear_predictions))
print("RMSE:", mean_squared_error(
    y_test, linear_predictions
) ** 0.5
)

# Decision Tree Regression
tree_model = DecisionTreeRegressor(random_state=42)
tree_model.fit(X_train, y_train)

tree_predictions = tree_model.predict(X_test)

print("\nDecision Tree Results")
print("R2 Score:", r2_score(y_test, tree_predictions))
print("MAE:", mean_absolute_error(y_test, tree_predictions))
print("RMSE:", mean_squared_error(
    y_test, tree_predictions
) ** 0.5
)

# Feature Importance
importance = pd.Series(
    tree_model.feature_importances_,
    index=X.columns
)

print("\nFeature Importance:")
print(importance)
print(importance)

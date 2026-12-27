import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Sample monthly sales data
sales = [
    10000, 11000, 12000, 13000, 12500, 14000,
    15000, 16000, 15500, 17000, 18000, 19000,
    20000, 21000, 22000, 23000, 22500, 24000,
    25000, 26000, 25500, 27000, 28000, 29000
]

dates = pd.date_range(
    start="2024-01-01",
    periods=len(sales),
    freq="MS"
)

df = pd.DataFrame({
    "date": dates,
    "sales": sales
})

df.set_index("date", inplace=True)

# Monthly Sales Trend
print("Monthly Sales:")
print(df)

# Moving Average
df["moving_average"] = df["sales"].rolling(window=3).mean()
print("\nMoving Average:")
print(df["moving_average"])

# Time Series Decomposition
decomposition = seasonal_decompose(
    df["sales"],
    model="additive",
    period=12
)

print("\nTrend:")
print(decomposition.trend)

# Stationarity Test
adf_result = adfuller(df["sales"])

print("\nADF Statistic:", adf_result[0])
print("P-value:", adf_result[1])

# Train and Test Split
train = df["sales"][:-3]
test = df["sales"][-3:]

# ARIMA Model
model = ARIMA(train, order=(1, 1, 1))
model_fit = model.fit()

predictions = model_fit.forecast(steps=3)

# Model Evaluation
mae = mean_absolute_error(test, predictions)
rmse = np.sqrt(mean_squared_error(test, predictions))

print("\nActual Sales:")
print(test)

print("\nPredicted Sales:")
print(predictions)

print("\nMAE:", mae)
print("RMSE:", rmse)

# Future Forecast
future_forecast = model_fit.forecast(steps=3)

print("\nFuture Sales Forecast:")
print(future_forecast)

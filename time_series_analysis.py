import pandas as pd
import numpy as np

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv("data/processed/task4_sample_data.csv")

df["order_date"] = pd.to_datetime(df["order_date"])
df.set_index("order_date", inplace=True)

sales = df["sales"].asfreq("MS")

# Moving Average
df["moving_average"] = sales.rolling(window=3).mean()
print("Moving Average:")
print(df["moving_average"])

# Time Series Decomposition
decomposition = seasonal_decompose(
    sales,
    model="additive",
    period=12
)

print("\nTrend:")
print(decomposition.trend)

# Stationarity Test
adf_result = adfuller(sales)

print("\nADF Statistic:", adf_result[0])
print("P-value:", adf_result[1])

# Train and Test Split
train = sales[:-3]
test = sales[-3:]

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

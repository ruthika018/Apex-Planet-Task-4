import pandas as pd
import numpy as np
from scipy import stats

# Sample dataset
data = {
    "sales": [10000, 12000, 15000, 18000, 20000,
              22000, 25000, 28000, 30000, 35000]
}

df = pd.DataFrame(data)

# Descriptive Statistics
print("Mean:", df["sales"].mean())
print("Median:", df["sales"].median())
print("Mode:", df["sales"].mode()[0])
print("Variance:", df["sales"].var())
print("Standard Deviation:", df["sales"].std())
print("Skewness:", df["sales"].skew())
print("Kurtosis:", df["sales"].kurtosis())

# Confidence Interval
confidence_interval = stats.t.interval(
    0.95,
    len(df["sales"]) - 1,
    loc=df["sales"].mean(),
    scale=stats.sem(df["sales"])
)

print("95% Confidence Interval:", confidence_interval)

# One-sample t-test
test_result = stats.ttest_1samp(df["sales"], popmean=20000)

print("T-test Result:", test_result)
print("P-value:", test_result.pvalue)

import pandas as pd
from scipy import stats

# Load Task 4 dataset
df = pd.read_csv("data/processed/task4_sample_data.csv")

sales = df["sales"]

# Descriptive Statistics
print("Mean:", sales.mean())
print("Median:", sales.median())
print("Mode:", sales.mode()[0])
print("Variance:", sales.var())
print("Standard Deviation:", sales.std())
print("Skewness:", sales.skew())
print("Kurtosis:", sales.kurtosis())

# 95% Confidence Interval
confidence_interval = stats.t.interval(
    0.95,
    len(sales) - 1,
    loc=sales.mean(),
    scale=stats.sem(sales)
)

print("95% Confidence Interval:", confidence_interval)

# One-sample t-test
test_result = stats.ttest_1samp(
    sales,
    popmean=4000
)

print("T-test Result:", test_result)
print("P-value:", test_result.pvalue)

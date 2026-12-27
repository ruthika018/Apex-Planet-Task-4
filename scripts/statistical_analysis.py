import pandas as pd
from scipy import stats

# Load sample dataset
df = pd.read_csv("data/processed/task4_sample_data.csv")

sales = df["sales"]

# 1. Descriptive Statistics
print("Mean:", sales.mean())
print("Median:", sales.median())
print("Mode:", sales.mode()[0])
print("Variance:", sales.var())
print("Standard Deviation:", sales.std())
print("Skewness:", sales.skew())
print("Kurtosis:", sales.kurtosis())

# 2. Confidence Interval
confidence_interval = stats.t.interval(
    0.95,
    len(sales) - 1,
    loc=sales.mean(),
    scale=stats.sem(sales)
)
print("\n95% Confidence Interval:", confidence_interval)

# 3. One-Sample T-Test
test_result = stats.ttest_1samp(sales, popmean=4000)
print("\nT-Test:", test_result)
print("P-value:", test_result.pvalue)

# 4. Chi-Square Test
df["sales_level"] = (
    df["sales"] >= df["sales"].median()
).map({True: "High", False: "Low"})

contingency_table = pd.crosstab(
    df["customer_id"],
    df["sales_level"]
)

chi2, p_value, dof, expected = stats.chi2_contingency(
    contingency_table
)

print("\nChi-Square Test:")
print("Chi-square:", chi2)
print("P-value:", p_value)

# 5. One-Way ANOVA
df["order_date"] = pd.to_datetime(df["order_date"])
df["quarter"] = df["order_date"].dt.quarter

quarter_groups = [
    group["sales"].values
    for _, group in df.groupby("quarter")
]

anova_result = stats.f_oneway(*quarter_groups)

print("\nANOVA Test:")
print("F-statistic:", anova_result.statistic)
print("P-value:", anova_result.pvalue)

# 6. Correlation Analysis
correlation = df[["advertising", "quantity", "price", "sales"]].corr()

print("\nCorrelation Matrix:")
print(correlation)

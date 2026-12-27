import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Load dataset
df = pd.read_csv("data/processed/task4_sample_data.csv")

# Customer-level data
customer_data = df.groupby("customer_id").agg({
    "sales": "sum",
    "quantity": "sum"
}).reset_index()

# Select features
X = customer_data[["sales", "quantity"]]

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# K-Means Clustering
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

customer_data["cluster"] = kmeans.fit_predict(X_scaled)

# Silhouette Score
score = silhouette_score(
    X_scaled,
    customer_data["cluster"]
)

print("Silhouette Score:", score)

# Display customer segments
print("\nCustomer Segmentation:")
print(customer_data)

# PCA Visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=customer_data["cluster"]
)

plt.title("Customer Segmentation")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.savefig("customer_segments.png")
plt.show()

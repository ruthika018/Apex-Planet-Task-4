import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Sample customer data
data = {
    "customer_id": range(1, 16),
    "total_spending": [
        1000, 1200, 1500, 1800, 2000,
        5000, 5200, 5500, 5800, 6000,
        9000, 9500, 10000, 11000, 12000
    ],
    "purchase_frequency": [
        2, 3, 2, 4, 3,
        5, 6, 5, 7, 6,
        8, 9, 8, 10, 9
    ]
}

df = pd.DataFrame(data)

# Select features
X = df[["total_spending", "purchase_frequency"]]

# Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply K-Means
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)

# Silhouette Score
score = silhouette_score(X_scaled, df["cluster"])
print("Silhouette Score:", score)

# Display customer segments
print("\nCustomer Segments:")
print(df)

# PCA for 2D visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=df["cluster"]
)

plt.title("Customer Segmentation")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.savefig("customer_segments.png")
plt.show()

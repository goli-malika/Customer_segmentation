import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("Mall_Customers.csv")

# Display first 5 rows
print(df.head())

# Select features for clustering
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Apply K-Means Clustering
kmeans = KMeans(n_clusters=5, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# Display cluster assignments
print(df[['CustomerID', 'Cluster']].head())

# Plot clusters
plt.figure(figsize=(8, 6))
plt.scatter(
    X['Annual Income (k$)'],
    X['Spending Score (1-100)'],
    c=df['Cluster']
)

# Plot cluster centers
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=200,
    marker='X'
)

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation using K-Means Clustering")
plt.show()

# CustomerID  Gender  Age  Annual Income (k$)  Spending Score (1-100)
#0           1    Male   19           15                    39
#1           2    Male   21           15                    81
#2           3  Female   20           16                    6
#3           4  Female   23           16                    77
#4           5  Female   31           17                    40
#   CustomerID  Cluster
#0           1        4
#1           2        2
#2           3        4
#3           4        2
#4           5        4
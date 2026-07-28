import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load Dataset
df = pd.read_csv("Mall_Customers.csv")

# Display Information
print(df.head())
print(df.info())
print(df.describe())

# Check Missing Values
print(df.isnull().sum())

# ---------------- GRAPH 1 ----------------
plt.figure(figsize=(6,4))
sns.countplot(x="Gender", data=df)
plt.title("Gender Distribution")
plt.show()

# ---------------- GRAPH 2 ----------------
plt.figure(figsize=(6,4))
plt.hist(df["Age"], bins=15, edgecolor="black")
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# Select Features
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# Elbow Method
wcss = []

for i in range(1,11):
    model = KMeans(n_clusters=i, random_state=42, n_init=10)
    model.fit(X)
    wcss.append(model.inertia_)

# ---------------- GRAPH 3 ----------------
plt.figure(figsize=(6,4))
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# Train KMeans
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X)

df["Cluster"] = clusters

# Silhouette Score
score = silhouette_score(X, clusters)
print("Silhouette Score:", score)

# ---------------- GRAPH 4 ----------------
plt.figure(figsize=(8,6))

plt.scatter(
    X["Annual Income (k$)"],
    X["Spending Score (1-100)"],
    c=clusters,
    cmap="rainbow",
    s=70
)

plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    color="black",
    marker="X",
    s=250,
    label="Centroids"
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.show()

# Predict New Customer Cluster
income = float(input("Enter Annual Income (k$): "))
score = float(input("Enter Spending Score (1-100): "))

new_customer = [[income, score]]

cluster = kmeans.predict(new_customer)

print("Predicted Customer Cluster:", cluster[0])
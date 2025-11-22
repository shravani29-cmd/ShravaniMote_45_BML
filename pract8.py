import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from statistics import mode   # <-- FIX: using statistics.mode

# -------------------- Load dataset --------------------
df = pd.read_csv("Iris.csv")

# Drop ID column
df = df.drop(columns=["Id"])

# -------------------- Encode target column --------------------
le = LabelEncoder()
df["Species"] = le.fit_transform(df["Species"])

# -------------------- Separate features & labels --------------------
X = df.drop("Species", axis=1)
y = df["Species"]

# -------------------- Scale features --------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------- Apply K-Means --------------------
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# -------------------- Map clusters to true labels --------------------
# Convert clusters into matching species labels using majority vote
label_map = {}

for c in range(3):   # cluster 0,1,2
    true_labels = y[clusters == c]
    label_map[c] = mode(true_labels)

mapped_labels = [label_map[c] for c in clusters]

# -------------------- Accuracy --------------------
accuracy = accuracy_score(y, mapped_labels)
print("K-Means Clustering Accuracy:", accuracy)

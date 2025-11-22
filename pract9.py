import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# -------------------- Load dataset --------------------
df = pd.read_csv("Iris.csv")

# Drop ID column
df = df.drop(columns=["Id"])

# Separate features and target
X = df.drop("Species", axis=1)
y = df["Species"]

# -------------------- Encode species for plotting --------------------
le = LabelEncoder()
y_encoded = le.fit_transform(y)   # 0,1,2 instead of Iris names

# -------------------- Standardize features --------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------- PCA to 2 components --------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# -------------------- Print explained variance --------------------
print("Explained Variance Ratio:", pca.explained_variance_ratio_)
print("Total Variance Covered:", sum(pca.explained_variance_ratio_))

# -------------------- PCA Scatter Plot --------------------
plt.figure(figsize=(7, 5))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_encoded, cmap="viridis")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA on Iris Dataset")
plt.colorbar(label="Species (encoded)")
plt.show()

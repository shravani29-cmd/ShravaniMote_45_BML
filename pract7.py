import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# -------------------- Load dataset --------------------
df = pd.read_csv("Iris.csv")

# Remove ID column
df = df.drop(columns=["Id"])

# -------------------- Encode target column --------------------
le = LabelEncoder()
df["Species"] = le.fit_transform(df["Species"])

# -------------------- Split features and target --------------------
X = df.drop("Species", axis=1)
y = df["Species"]

# -------------------- Feature Scaling (important for KNN) --------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# -------------------- Train-test split --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -------------------- Train KNN model --------------------
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# -------------------- Predict --------------------
y_pred = knn.predict(X_test)

# -------------------- Evaluate --------------------
accuracy = accuracy_score(y_test, y_pred)
print("KNN Accuracy:", accuracy)

print("\nClassification Report:\n", classification_report(y_test, y_pred))

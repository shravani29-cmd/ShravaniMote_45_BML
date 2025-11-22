import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# -------------------- Load dataset --------------------
df = pd.read_csv("Iris.csv")

# Remove ID column
df = df.drop(columns=["Id"])

# -------------------- Encode categorical class --------------------
le = LabelEncoder()
df["Species"] = le.fit_transform(df["Species"])

# -------------------- Split into features and target --------------------
X = df.drop("Species", axis=1)
y = df["Species"]

# -------------------- Train-test split --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -------------------- Train Decision Tree model --------------------
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# -------------------- Predict --------------------
y_pred = model.predict(X_test)

# -------------------- Evaluate --------------------
accuracy = accuracy_score(y_test, y_pred)
print("Decision Tree Accuracy:", accuracy)

print("\nClassification Report:\n", classification_report(y_test, y_pred))

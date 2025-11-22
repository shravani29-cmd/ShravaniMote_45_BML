import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -------------------- Load dataset --------------------
df = pd.read_csv("Iris.csv")

# Remove ID column (not needed for ML)
df = df.drop(columns=["Id"])

# -------------------- Encode categorical target --------------------
le = LabelEncoder()
df["Species"] = le.fit_transform(df["Species"])

# -------------------- Split data into X and y --------------------
X = df.drop("Species", axis=1)
y = df["Species"]

# -------------------- Train-test split --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -------------------- Train Logistic Regression model --------------------
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# -------------------- Make predictions --------------------
y_pred = model.predict(X_test)

# -------------------- Evaluate accuracy --------------------
accuracy = accuracy_score(y_test, y_pred)
print("Logistic Regression Accuracy:", accuracy)

# Optional detailed report
print("\nClassification Report:\n", classification_report(y_test, y_pred))

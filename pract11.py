import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report

# -------------------- Load dataset --------------------
df = pd.read_csv("Iris.csv")

# Drop ID column
df = df.drop(columns=["Id"])

# -------------------- Encode target column --------------------
le = LabelEncoder()
df["Species"] = le.fit_transform(df["Species"])

# -------------------- Split features & labels --------------------
X = df.drop("Species", axis=1)
y = df["Species"]

# -------------------- Train-Test Split --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -------------------- AdaBoost Classifier --------------------
model = AdaBoostClassifier(
    n_estimators=50,        # Number of weak learners
    learning_rate=1.0,
    random_state=42
)

model.fit(X_train, y_train)

# -------------------- Predictions --------------------
y_pred = model.predict(X_test)

# -------------------- Accuracy --------------------
accuracy = accuracy_score(y_test, y_pred)
print("AdaBoost Accuracy:", accuracy)

# Detailed results
print("\nClassification Report:\n", classification_report(y_test, y_pred))

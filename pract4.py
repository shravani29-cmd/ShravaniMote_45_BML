import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# -------------------- Load dataset --------------------
df = pd.read_csv("Iris.csv")

# Remove ID column (not useful)
df = df.drop(columns=["Id"])

# -------------------- Encode target column --------------------
le = LabelEncoder()
df["Species"] = le.fit_transform(df["Species"])

# -------------------- Split features and target --------------------
X = df.drop("Species", axis=1)
y = df["Species"]

# -------------------- Train-test split --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -------------------- Train Naive Bayes model --------------------
model = GaussianNB()
model.fit(X_train, y_train)

# -------------------- Make predictions --------------------
y_pred = model.predict(X_test)

# -------------------- Evaluate accuracy --------------------
accuracy = accuracy_score(y_test, y_pred)
print("Naive Bayes Accuracy:", accuracy)

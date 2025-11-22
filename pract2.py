import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ---------- 1) Load dataset ----------
df = pd.read_csv("Iris.csv")

# ---------- 2) Drop unwanted columns ----------
df = df.drop(columns=["Id"])   # Id is not useful for ML

# ---------- 3) Encode categorical column ----------
le = LabelEncoder()
df["Species"] = le.fit_transform(df["Species"])

# ---------- 4) Scale numerical features ----------
scaler = StandardScaler()
num_cols = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

df[num_cols] = scaler.fit_transform(df[num_cols])

# ---------- 5) Display processed data ----------
print(df.head())

# ---------- 6) Save cleaned data (optional) ----------
df.to_csv("Iris_preprocessed.csv", index=False)

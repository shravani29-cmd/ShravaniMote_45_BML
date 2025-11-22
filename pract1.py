import pandas as pd

# Load the CSV file
df = pd.read_csv("Iris.csv")

# Display first 5 rows
print(df.head())

# Extract a specific column
print(df["Species"])

# Filter rows (example: age > 30)
filtered_data = df[df["Id"] >50]
print(filtered_data)

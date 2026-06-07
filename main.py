import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("../data/dataset.csv")

print("Dataset loaded successfully")

# Keep only numeric columns
data = data.select_dtypes(include=["float64", "int64"])

# Remove invalid values
data = data.replace([float('inf'), float('-inf')], 0)
data = data.fillna(0)

print("Dataset shape:", data.shape)

# Scale the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# Train Isolation Forest model
model = IsolationForest(
    contamination=0.05,
    random_state=42
)

model.fit(scaled_data)

# Predict anomalies
predictions = model.predict(scaled_data)

# Count anomalies
anomalies = (predictions == -1).sum()

print("Total anomalies detected:", anomalies)

# Save results
results = pd.DataFrame(predictions, columns=["Anomaly"])
results.to_csv("../results.csv", index=False)

print("Results saved successfully")

# Visualization
plt.figure()
plt.hist(predictions, bins=3)

plt.title("Anomaly Detection Results")
plt.xlabel("Prediction (-1 = anomaly, 1 = normal)")
plt.ylabel("Count")

plt.show()

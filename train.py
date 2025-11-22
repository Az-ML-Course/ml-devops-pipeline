import joblib
import os
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# Ensure model directory exists
os.makedirs("model", exist_ok=True)

# Load dataset
X, y = load_iris(return_X_y=True)

# Train a simple model
model = RandomForestClassifier()
model.fit(X, y)

# Save model
model_path = "model/iris_model.pkl"
joblib.dump(model, model_path)

print(f"Model trained and saved to {model_path}")

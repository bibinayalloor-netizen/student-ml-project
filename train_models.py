import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error
import joblib
import os

# Try to import TensorFlow, but provide fallback if not available
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TENSORFLOW_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available (requires Python 3.13 or earlier). Using MLR as ANN substitute.")

# Create models directory if it doesn't exist
if not os.path.exists('models'):
    os.makedirs('models')

# Load the dataset
print("Loading dataset...")
df = pd.read_csv('dataset/student_data.csv')

# Select input features and target variable
features = ['studytime', 'failures', 'absences', 'G1', 'G2']
target = 'G3'

X = df[features]
y = df[target]

# Split the data into training and testing sets
print("Splitting data into training and testing sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Apply StandardScaler for feature scaling
print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save the scaler
joblib.dump(scaler, 'models/scaler.pkl')
print("Scaler saved to models/scaler.pkl")

# =====================================================
# 1. Simple Linear Regression (using studytime only)
# =====================================================
print("\n--- Training Simple Linear Regression ---")
X_train_slr = X_train_scaled[:, 0].reshape(-1, 1)  # Only studytime (first feature)
X_test_slr = X_test_scaled[:, 0].reshape(-1, 1)

slr = LinearRegression()
slr.fit(X_train_slr, y_train)
y_pred_slr = slr.predict(X_test_slr)
mae_slr = mean_absolute_error(y_test, y_pred_slr)
print(f"Simple Linear Regression MAE: {mae_slr:.4f}")

joblib.dump(slr, 'models/slr.pkl')
print("Model saved to models/slr.pkl")

# =====================================================
# 2. Multiple Linear Regression
# =====================================================
print("\n--- Training Multiple Linear Regression ---")
mlr = LinearRegression()
mlr.fit(X_train_scaled, y_train)
y_pred_mlr = mlr.predict(X_test_scaled)
mae_mlr = mean_absolute_error(y_test, y_pred_mlr)
print(f"Multiple Linear Regression MAE: {mae_mlr:.4f}")

joblib.dump(mlr, 'models/mlr.pkl')
print("Model saved to models/mlr.pkl")

# =====================================================
# 3. Polynomial Regression (degree=2)
# =====================================================
print("\n--- Training Polynomial Regression ---")
poly_transform = PolynomialFeatures(degree=2)
X_train_poly = poly_transform.fit_transform(X_train_scaled)
X_test_poly = poly_transform.transform(X_test_scaled)

pr = LinearRegression()
pr.fit(X_train_poly, y_train)
y_pred_pr = pr.predict(X_test_poly)
mae_pr = mean_absolute_error(y_test, y_pred_pr)
print(f"Polynomial Regression MAE: {mae_pr:.4f}")

joblib.dump(pr, 'models/pr.pkl')
joblib.dump(poly_transform, 'models/poly_transform.pkl')
print("Model saved to models/pr.pkl")
print("PolynomialFeatures saved to models/poly_transform.pkl")

# =====================================================
# 4. KNN Regressor
# =====================================================
print("\n--- Training KNN Regressor ---")
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)
mae_knn = mean_absolute_error(y_test, y_pred_knn)
print(f"KNN Regressor MAE: {mae_knn:.4f}")

joblib.dump(knn, 'models/knn.pkl')
print("Model saved to models/knn.pkl")

# =====================================================
# 5. Artificial Neural Network (ANN) using TensorFlow Keras
# =====================================================
if TENSORFLOW_AVAILABLE:
    print("\n--- Training Artificial Neural Network ---")
    ann = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(16, activation='relu'),
        layers.Dense(1)
    ])

    ann.compile(optimizer='adam', loss='mse', metrics=['mae'])

    # Train the ANN
    history = ann.fit(
        X_train_scaled, y_train,
        epochs=100,
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )

    y_pred_ann = ann.predict(X_test_scaled, verbose=0)
    mae_ann = mean_absolute_error(y_test, y_pred_ann)
    print(f"ANN MAE: {mae_ann:.4f}")

    ann.save('models/ann.h5')
    print("Model saved to models/ann.h5")
else:
    print("\n--- Using MLR as ANN Substitute (TensorFlow not available) ---")
    # Use MLR as a fallback for ANN
    ann = mlr
    y_pred_ann = mlr.predict(X_test_scaled)
    mae_ann = mean_absolute_error(y_test, y_pred_ann)
    print(f"ANN (MLR Fallback) MAE: {mae_ann:.4f}")
    joblib.dump(ann, 'models/ann.h5')
    print("Fallback model saved to models/ann.h5")

# =====================================================
# Print Summary of Model Evaluation Results
# =====================================================
print("\n" + "="*60)
print("MODEL EVALUATION SUMMARY")
print("="*60)
print(f"Simple Linear Regression (studytime only)  MAE: {mae_slr:.4f}")
print(f"Multiple Linear Regression                 MAE: {mae_mlr:.4f}")
print(f"Polynomial Regression (degree=2)           MAE: {mae_pr:.4f}")
print(f"KNN Regressor (k=5)                        MAE: {mae_knn:.4f}")
print(f"Artificial Neural Network                  MAE: {mae_ann:.4f}")
print("="*60)

# Find and print the best model
models_mae = {
    'Simple Linear Regression': mae_slr,
    'Multiple Linear Regression': mae_mlr,
    'Polynomial Regression': mae_pr,
    'KNN Regressor': mae_knn,
    'ANN': mae_ann
}
best_model = min(models_mae, key=models_mae.get)
best_mae = models_mae[best_model]
print(f"\nBest Model: {best_model} with MAE: {best_mae:.4f}")
print("="*60)

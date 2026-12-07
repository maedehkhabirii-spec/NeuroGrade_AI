# ============================================
# NeuroGrade AI - Quick Model Training Script
# ============================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
import joblib
import os

print("=" * 60)
print("🧠 NeuroGrade AI - Model Training")
print("=" * 60)

# ============================================
# 1. Load Dataset
# ============================================
print("\n[1/6] Loading dataset...")
DATA_PATH = "Dataset/TCGA_InfoWithGrade.csv"

try:
    df = pd.read_csv(DATA_PATH)
    print(f"✅ Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")
except FileNotFoundError:
    print(f"❌ Error: File not found at {DATA_PATH}")
    print("Please make sure the dataset is in the Dataset/ folder")
    exit(1)

# ============================================
# 2. Prepare Data
# ============================================
print("\n[2/6] Preparing data...")
X = df.drop('Grade', axis=1)
y = df['Grade']
feature_names = list(X.columns)

print(f"✅ Features: {len(feature_names)}")
print(f"✅ Target distribution: LGG={sum(y==0)}, GBM={sum(y==1)}")

# ============================================
# 3. Train-Test Split
# ============================================
print("\n[3/6] Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"✅ Training set: {len(X_train)} samples")
print(f"✅ Test set: {len(X_test)} samples")

# ============================================
# 4. Feature Scaling
# ============================================
print("\n[4/6] Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✅ Features standardized")

# ============================================
# 5. Train KNN Model (Optimized)
# ============================================
print("\n[5/6] Training KNN model...")
print("   This may take a few minutes...")

# Parameter grid
param_grid = {
    'n_neighbors': [3, 5, 7, 9, 11],
    'metric': ['euclidean', 'manhattan'],
    'weights': ['uniform', 'distance']
}

# Stratified 10-Fold CV
cv_strategy = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# GridSearchCV
grid_search = GridSearchCV(
    estimator=KNeighborsClassifier(),
    param_grid=param_grid,
    scoring='f1',
    cv=cv_strategy,
    n_jobs=-1,
    verbose=0
)

grid_search.fit(X_train_scaled, y_train)

best_model = grid_search.best_estimator_
best_params = grid_search.best_params_

print(f"✅ Best parameters: {best_params}")

# Evaluate on test set
y_pred = best_model.predict(X_test_scaled)
test_accuracy = accuracy_score(y_test, y_pred)
test_f1 = f1_score(y_test, y_pred)
test_recall = recall_score(y_test, y_pred)

print(f"\n📊 Test Performance:")
print(f"   • Accuracy: {test_accuracy:.4f}")
print(f"   • F1-Score: {test_f1:.4f}")
print(f"   • Recall: {test_recall:.4f}")

# ============================================
# 6. Save Model and Artifacts
# ============================================
print("\n[6/6] Saving model and artifacts...")

# Create Models directory
os.makedirs('Models', exist_ok=True)

# Save model
joblib.dump(best_model, 'Models/best_knn_model.pkl')
print("✅ Model saved: Models/best_knn_model.pkl")

# Save scaler
joblib.dump(scaler, 'Models/scaler.pkl')
print("✅ Scaler saved: Models/scaler.pkl")

# Save feature names
joblib.dump(feature_names, 'Models/feature_names.pkl')
print("✅ Feature names saved: Models/feature_names.pkl")

# Save metadata
metadata = {
    'best_params': best_params,
    'test_accuracy': test_accuracy,
    'test_f1': test_f1,
    'test_recall': test_recall,
    'n_features': len(feature_names),
    'feature_names': feature_names
}
joblib.dump(metadata, 'Models/model_metadata.pkl')
print("✅ Metadata saved: Models/model_metadata.pkl")

print("\n" + "=" * 60)
print("✅ MODEL TRAINING COMPLETE!")
print("=" * 60)
print("\n🚀 Next step: Run the Flask app")
print("   python app.py")
print("\n🌐 Then open: http://127.0.0.1:5000")
print("=" * 60)
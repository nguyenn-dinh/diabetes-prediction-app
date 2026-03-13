import joblib
import os
from src.data_loader import load_data
from src.model import build_pipeline
from src.evaluate import run_evaluation

# Đảm bảo folder models tồn tại
os.makedirs('models', exist_ok=True)

# 1. Load data
X_train, X_test, y_train, y_test = load_data('data/diabetes_prediction_dataset.csv')

# 2. Build & Train
pipeline = build_pipeline()
print("🚀 Đang huấn luyện mô hình...")
pipeline.fit(X_train, y_train)

# 3. Evaluate
run_evaluation(pipeline, X_test, y_test)

# 4. Save
joblib.dump(pipeline, 'models/diabetes_model.pkl')
print("✅ Đã lưu model: models/diabetes_model.pkl")
# 🏥 Diabetes Prediction System

An end-to-end Machine Learning project designed to predict diabetes risk based on medical health indicators. This project features a robust data processing pipeline and an interactive web interface.

## 🚀 Features
- **Machine Learning Pipeline:** Automated data cleaning, scaling (StandardScaler), and encoding (OneHotEncoder).
- **Random Forest Classifier:** A high-performance model trained to detect patterns in health data.
- **Interactive Web App:** Built with Streamlit for real-time predictions.
- **Model Persistence:** Pre-trained models are serialized using Joblib for efficient deployment.

## 📂 Project Structure
- `data/`: Contains the raw and processed datasets.
- `models/`: Stores the trained `.pkl` model files.
- `src/`: Core logic for data preprocessing, model architecture, and evaluation.
- `main.py`: Entry point for training and evaluating the model.
- `app.py`: Streamlit application for the user interface.

## 🛠 Installation & Usage

### 1. Clone the repository
```bash
git clone [https://github.com/nguyenn-dinh/diabetes-prediction-app.git](https://github.com/nguyenn-dinh/diabetes-prediction-app.git)
cd diabetes-prediction-app

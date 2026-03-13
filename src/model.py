from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from src.preprocess import get_preprocessor

def build_pipeline():
    return Pipeline(steps=[
        ('preprocessor', get_preprocessor()),
        ('classifier ', RandomForestClassifier(n_estimators=100, random_state=42))
    
    ])

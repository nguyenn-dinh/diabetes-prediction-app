from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

def get_preprocessor():
    num_features = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
    cat_features = ['gender', 'smoking_history']
    # hypertension và heart_disease là 0/1 nên không cần xử lý (passthrough)
    passthrough_features = ['hypertension', 'heart_disease']

    return ColumnTransformer(transformers=[
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features),
        ('pass', 'passthrough', passthrough_features)
    ])
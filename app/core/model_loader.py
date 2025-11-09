import joblib

MODEL_PATH = "random_forest_model.pkl"

def load_model():
    """Carrega o modelo Random Forest"""
    model = joblib.load(MODEL_PATH)
    labels = {0: "ARTIFICIAL", 1: "REAL"}
    return model, labels
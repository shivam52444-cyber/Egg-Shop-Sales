import joblib

MODEL_PATH = "models/sarima_v1.pkl"

def load_model():
    try:
        model = joblib.load(MODEL_PATH)
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {str(e)}")
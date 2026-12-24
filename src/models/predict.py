import joblib
import pandas as pd
import os

model_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../models/tuned/tuned_forest.pkl")
)


def load_model():
    return joblib.load(model_path)


def predict(input_data: pd.DataFrame) :
    model = load_model()
    prediction = model.predict(input_data)
    return prediction


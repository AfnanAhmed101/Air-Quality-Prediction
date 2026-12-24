import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from  src.preprocessing.preprocessing import create_preprocessor

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
import joblib

def train_model() :

    data_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../data/processed/data.csv")
    )
    df = pd.read_csv(data_path)


    df.dropna(subset = ["PM2.5"], inplace = True)

    X = df.drop(columns=["No", "datetime", "PM2.5"])
    Y = df["PM2.5"]

    X_train, X_test, y_train, y_test = train_test_split(X, Y, random_state=42, test_size = 0.2)



    numerical_cols = X_train.select_dtypes(include = ["number"]).columns
    categorical_cols = X_train.select_dtypes(include = ["object"]).columns
    transformer = create_preprocessor(numerical_cols, categorical_cols)

    # These are Hyperparameter Tuned parameters taken from the notebooks/03_model_experimentation.ipynb
    params = {
        "n_estimators": 100,
        "min_samples_split": 5,
        "min_samples_leaf": 1,
        "max_features": 0.7,
        "max_depth": 100
    }


    model = Pipeline([
        ("transformer", transformer),
        ("model", RandomForestRegressor(**params))
    ])

    model.fit(X_train, y_train)

    model_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../models/tuned/tuned_forest.pkl")
    )

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print("Tuned model trained and saved successfully!")

    return model, X_test, y_test
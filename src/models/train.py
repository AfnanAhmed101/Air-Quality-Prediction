import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from  src.preprocessing.preprocessing import create_preprocessor

import pandas as pd
from sklearn.model_selection import train_test_split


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

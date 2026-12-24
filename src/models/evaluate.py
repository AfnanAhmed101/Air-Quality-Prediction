import pandas as pd
from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    mean_squared_error
)


def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    result = pd.DataFrame(
        [mse, rmse, mae],
        index=["MSE", "RMSE", "MAE"]
    ).rename(columns={0: "Value"})

    return result
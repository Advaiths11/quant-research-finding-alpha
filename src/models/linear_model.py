from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

"""

Idea for later: Range the rturn values for model guessing:

- Let the model guess the value for the next day return using previous day return
- Let the model assume the range of ± for previous day return.
- Use that range to guess anywhere in between for the next day return.
- Guessing is done using historical data patterns (model)
- The range guessing is just an additional factor for improving pattern recognition

    - Example, Stock XYZ has muliple rows of data (previous and next day return)
    - Latest previous day return is +0.02, and next day return is unknown
    - Model sets guessing range for next day return ±0.03 based on historical return range movements
    - Using the linear regression model and range guessing, it finds the next day return value.

"""


def train_linear_return_model(
    training_file_path: str,
    output_directory: str,
) -> LinearRegression:
    """
    Train a linear regression model to predict next-day returns
    using previous-day returns.
    """

    training_path = Path(training_file_path)
    output_path = Path(output_directory)

    if not training_path.exists():
        raise FileNotFoundError(
            f"Training dataset was not found: {training_path}"
        )

    output_path.mkdir(parents=True, exist_ok=True)

    training_data = pd.read_parquet(training_path)

    if training_data.empty:
        raise ValueError("The training dataset is empty.")

    required_columns = {
        "previous_day_return",
        "next_day_return",
    }

    missing_columns = required_columns - set(training_data.columns)

    if missing_columns:
        raise ValueError(
            f"Training dataset is missing columns: "
            f"{sorted(missing_columns)}"
        )

    feature_data = training_data[
        ["previous_day_return"]
    ]

    target_data = training_data[
        "next_day_return"
    ]

    model = LinearRegression()

    """
    model.fit():

    Take every historical stock observation
            ↓
    Calculate the averages
                ↓
    Calculate the covariance between
    previous-day and next-day returns
                ↓
    Calculate the variance of previous-day returns
                ↓
    Compute the optimal coefficient
                ↓
    Compute the optimal intercept
                ↓
    Store them inside the model
    
    """

    model.fit(
        feature_data,
        target_data,
    )

    model_file_path = output_path / "linear_return_model.joblib"

    joblib.dump(
        model,
        model_file_path,
    )

    print(f"\nLinear model saved to: {model_file_path}")
    print(f"Model coefficient: {model.coef_[0]}")
    print(f"Model intercept: {model.intercept_}")

    return model
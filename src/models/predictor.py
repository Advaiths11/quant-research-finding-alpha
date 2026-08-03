from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression


def predict_next_day_returns(
    model_file_path: str,
    test_file_path: str,
    output_directory: str,
) -> pd.DataFrame:
    """
    Generate next-day return predictions using the trained model.
    """

    model_path = Path(model_file_path)
    test_path = Path(test_file_path)
    output_path = Path(output_directory)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file was not found: {model_path}"
        )

    if not test_path.exists():
        raise FileNotFoundError(
            f"Test dataset was not found: {test_path}"
        )

    output_path.mkdir(parents=True, exist_ok=True)

    model: LinearRegression = joblib.load(model_path)

    test_data = pd.read_parquet(test_path)

    if test_data.empty:
        raise ValueError("The test dataset is empty.")

    test_data["predicted_next_day_return"] = model.predict(
        test_data[["previous_day_return"]]
    )

    output_file_path = (
        output_path / "prediction_results.parquet"
    )

    test_data.to_parquet(
        output_file_path,
        index=False,
    )

    print(f"\nPredictions saved to: {output_file_path}")

    return test_data
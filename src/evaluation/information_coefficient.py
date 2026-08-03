from pathlib import Path

import pandas as pd


def calculate_information_coefficient(
    prediction_file_path: str,
    output_directory: str,
) -> float:
    """
    Calculate the mean daily cross-sectional
    Information Coefficient.

    1. Takes all stock predictions for that date.
    2. Compares them with the actual next-day returns.
    3. Calculates one Pearson correlation for that day.
    4. Repeats across all test dates.
    5. Averages those daily correlations.
    """

    prediction_path = Path(prediction_file_path)
    output_path = Path(output_directory)

    if not prediction_path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {prediction_path}"
        )

    output_path.mkdir(parents=True, exist_ok=True)

    prediction_data = pd.read_parquet(prediction_path)

    daily_information_coefficients = []

    grouped_predictions = prediction_data.groupby("date")

    for _, daily_data in grouped_predictions:

        if len(daily_data) < 2:
            continue

        daily_ic = daily_data[
            "predicted_next_day_return"
        ].corr(
            daily_data["next_day_return"],
            method="pearson",
        )

        if pd.notna(daily_ic):
            daily_information_coefficients.append(
                daily_ic
            )

    if len(daily_information_coefficients) == 0:
        raise ValueError(
            "No daily Information Coefficients could be calculated."
        )

    mean_information_coefficient = (
        sum(daily_information_coefficients)
        / len(daily_information_coefficients)
    )

    results = pd.DataFrame(
        {
            "metric": [
                "mean_daily_information_coefficient"
            ],
            "value": [
                mean_information_coefficient
            ],
        }
    )

    output_file_path = (
        output_path / "information_coefficient.csv"
    )

    results.to_csv(
        output_file_path,
        index=False,
    )

    print(
        "\nMean Daily Information Coefficient:"
        f" {mean_information_coefficient:.6f}"
    )

    print(
        f"Evaluated {len(daily_information_coefficients)} "
        "trading days."
    )

    return mean_information_coefficient
from pathlib import Path

import pandas as pd


def create_return_dataset(
    input_file_path: str,
    output_directory: str,
) -> pd.DataFrame:
    """
    Create the previous-day-return feature and next-day-return target.
    """

    input_path = Path(input_file_path)
    output_path = Path(output_directory)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Cleaned stock data file was not found: {input_path}"
        )

    output_path.mkdir(parents=True, exist_ok=True)

    stock_data = pd.read_parquet(input_path)

    stock_data = stock_data.sort_values(
        by=["ticker", "date"]
    ).reset_index(drop=True)

    stock_data["previous_day_return"] = (
        stock_data
        .groupby("ticker")["adjusted_close"]
        .pct_change()
    )

    stock_data["next_day_return"] = (
        stock_data
        .groupby("ticker")["previous_day_return"]
        .shift(-1)
    )

    return_data = stock_data[
        [
            "date",
            "ticker",
            "previous_day_return",
            "next_day_return",
        ]
    ].copy()

    return_data = return_data.dropna(
        subset=[
            "previous_day_return",
            "next_day_return",
        ]
    )

    return_data = return_data.sort_values(
        by=["date", "ticker"]
    ).reset_index(drop=True)

    output_file_path = output_path / "return_dataset.parquet"

    return_data.to_parquet(
        output_file_path,
        index=False,
    )

    print(f"Return dataset saved to: {output_file_path}")

    return return_data
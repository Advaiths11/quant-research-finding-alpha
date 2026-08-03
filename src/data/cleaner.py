from pathlib import Path

import pandas as pd


def clean_raw_stock_data(
    input_file_path: str,
    output_directory: str,
) -> pd.DataFrame:
    """
    Load, clean, restructure, and save the raw stock-price dataset.

    Cleaned data
    One row per date and ticker
    8 ordinary columns
    """

    input_path = Path(input_file_path)
    output_path = Path(output_directory)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Raw stock data file was not found: {input_path}"
        )

    output_path.mkdir(parents=True, exist_ok=True)

    stock_data = pd.read_parquet(input_path)

    cleaned_data = (
        stock_data
        .stack(level=0, future_stack=True)
        .reset_index()
    )

    cleaned_data = cleaned_data.rename(
        columns={
            "Date": "date",
            "Ticker": "ticker",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adjusted_close",
            "Volume": "volume",
        }
    )

    cleaned_data = cleaned_data[
        [
            "date",
            "ticker",
            "open",
            "high",
            "low",
            "close",
            "adjusted_close",
            "volume",
        ]
    ]

    cleaned_data = cleaned_data.sort_values(
        by=["date", "ticker"]
    ).reset_index(drop=True)

    cleaned_data = cleaned_data.drop_duplicates(
        subset=["date", "ticker"]
    )

    price_columns = [
        "open",
        "high",
        "low",
        "close",
        "adjusted_close",
    ]

    cleaned_data[price_columns] = cleaned_data[
        price_columns
    ].apply(pd.to_numeric, errors="coerce")

    cleaned_data["volume"] = pd.to_numeric(
        cleaned_data["volume"],
        errors="coerce",
    )

    cleaned_data = cleaned_data.dropna(
        subset=[
            "date",
            "ticker",
            "adjusted_close",
        ]
    )

    cleaned_data = cleaned_data[
        cleaned_data["adjusted_close"] > 0
    ]

    cleaned_data = cleaned_data[
        cleaned_data["volume"] >= 0
    ]

    cleaned_file_path = output_path / "cleaned_stock_prices.parquet"

    cleaned_data.to_parquet(
        cleaned_file_path,
        index=False,
    )

    print(f"Cleaned stock data saved to: {cleaned_file_path}")

    return cleaned_data
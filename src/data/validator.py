from pathlib import Path

import pandas as pd


def validate_raw_stock_data(
    file_path: str,
    expected_tickers: list[str],
) -> None:
    """
    Validate the structure of the downloaded raw stock dataset.
    """

    data_path = Path(file_path)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Raw stock data file was not found: {data_path}"
        )

    stock_data = pd.read_parquet(data_path)

    if stock_data.empty:
        raise ValueError("The raw stock dataset is empty.")

    if not isinstance(stock_data.columns, pd.MultiIndex):
        raise ValueError(
            "Expected the raw stock dataset to have MultiIndex columns."
        )

    downloaded_tickers = set(
        stock_data.columns.get_level_values(0)
    )

    missing_tickers = set(expected_tickers) - downloaded_tickers

    if missing_tickers:
        raise ValueError(
            f"Missing tickers in the raw dataset: {sorted(missing_tickers)}"
        )

    required_fields = {
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume",
    }

    for ticker in expected_tickers:
        ticker_fields = set(stock_data[ticker].columns)

        missing_fields = required_fields - ticker_fields

        if missing_fields:
            raise ValueError(
                f"{ticker} is missing fields: {sorted(missing_fields)}"
            )

    if not isinstance(stock_data.index, pd.DatetimeIndex):
        raise ValueError(
            "The raw stock dataset index must contain dates."
        )

    if stock_data.index.has_duplicates:
        raise ValueError(
            "The raw stock dataset contains duplicate dates."
        )

    if not stock_data.index.is_monotonic_increasing:
        raise ValueError(
            "The raw stock dataset dates are not in chronological order."
        )

    print("Raw stock data validation passed.")
    print(f"Validated tickers: {len(expected_tickers)}")
    print(f"Validated trading dates: {len(stock_data)}")
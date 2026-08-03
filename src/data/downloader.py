from pathlib import Path

import pandas as pd
import yfinance as yf

def download_stock_data(
        tickers: list[str],
        start_date: str,
        end_date: str | None,
        interval: str,
        output_directory: str,
) -> pd.DataFrame:
    """
    Download historical stock data and save it as a Parquet file.

    Raw data
    Wide MultiIndex format
    40 stocks × 6 fields
    """

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    stock_data = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        interval=interval,
        auto_adjust=False,
        group_by="ticker",
        threads=False,
        )

    if stock_data.empty:
        raise ValueError("No stock data was downloaded.")

    file_path = output_path / "stock_prices.parquet"
    stock_data.to_parquet(file_path)

    print(f"Stock data saved to: {file_path}")

    return stock_data
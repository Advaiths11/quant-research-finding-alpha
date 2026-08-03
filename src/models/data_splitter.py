from pathlib import Path

import pandas as pd


def split_return_dataset(
    input_file_path: str,
    output_directory: str,
    train_fraction: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the return dataset chronologically into training and test datasets.
    """

    input_path = Path(input_file_path)
    output_path = Path(output_directory)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Return dataset was not found: {input_path}"
        )

    if not 0 < train_fraction < 1:
        raise ValueError(
            "train_fraction must be greater than 0 and less than 1."
        )

    output_path.mkdir(parents=True, exist_ok=True)

    return_data = pd.read_parquet(input_path)

    if return_data.empty:
        raise ValueError("The return dataset is empty.")

    return_data = return_data.sort_values(
        by=["date", "ticker"]
    ).reset_index(drop=True)

    unique_dates = return_data["date"].sort_values().unique()

    split_position = int(
        len(unique_dates) * train_fraction
    )

    split_date = unique_dates[split_position]

    training_data = return_data[
        return_data["date"] < split_date
    ].copy()

    test_data = return_data[
        return_data["date"] >= split_date
    ].copy()

    if training_data.empty:
        raise ValueError("The training dataset is empty.")

    if test_data.empty:
        raise ValueError("The test dataset is empty.")

    training_file_path = output_path / "training_data.parquet"
    test_file_path = output_path / "test_data.parquet"

    training_data.to_parquet(
        training_file_path,
        index=False,
    )

    test_data.to_parquet(
        test_file_path,
        index=False,
    )

    print(f"Training data saved to: {training_file_path}")
    print(f"Test data saved to: {test_file_path}")
    print(f"Split date: {pd.Timestamp(split_date).date()}")

    return training_data, test_data
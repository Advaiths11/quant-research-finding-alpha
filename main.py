from src.config.load import load_yaml_config
from src.data.downloader import download_stock_data
from src.data.validator import validate_raw_stock_data
from src.data.cleaner import clean_raw_stock_data
from src.features.return_features import create_return_dataset
from src.models.data_splitter import split_return_dataset
from src.models.linear_model import train_linear_return_model
from src.models.predictor import predict_next_day_returns
from src.evaluation.information_coefficient import calculate_information_coefficient

"""
Project Pipline:

Previous-day return
        ↓
Model predicts next-day return
        ↓
Compare prediction with actual next-day return
        ↓
Calculate Information Coefficient

"""


def main() -> None:
    base_config = load_yaml_config("config/base.yaml")
    stock_config = load_yaml_config("config/stocks.yaml")

    tickers = stock_config["tickers"]

    data_config = base_config["data"]
    paths_config = base_config["paths"]

#Pipeline (1): Download data
    stock_data = download_stock_data(
        tickers = tickers,
        start_date = data_config["start_date"],
        end_date = data_config["end_date"],
        interval = data_config["interval"],
        output_directory=paths_config["raw_data"]
    )
    
#raw data (downloaded data)
    print("\nDownload Completed.")
    print(f"Rows downloaded: {len(stock_data)}")
    print(f"Columns downloaded: {len(stock_data.columns)}\n")

    raw_file_path = (f"{paths_config['raw_data']}/stock_prices.parquet")

#Pipeline (2): Validate
    validate_raw_stock_data(file_path = raw_file_path, expected_tickers=tickers)

#Pipeline (3): Clean
    cleaned_data = clean_raw_stock_data(
        input_file_path=raw_file_path,
        output_directory=paths_config["interim_data"],
    )

#interim data (validated and cleaned)
    print("\nCleaning completed.")
    print(f"Cleaned rows: {len(cleaned_data)}")
    print(f"Cleaned columns: {len(cleaned_data.columns)}")

    cleaned_file_path = (
        f"{paths_config['interim_data']}/cleaned_stock_prices.parquet"
    )

#Pipeline (4): Create return dataset (training/test data)
    return_data = create_return_dataset(
        input_file_path=cleaned_file_path,
        output_directory=paths_config["processed_data"]
    )

#processed data (Final machine learning data with adjusted columns)
    print("\nReturn dataset creation completed.")
    print(f"Return dataset rows: {len(return_data)}")
    print(f"Return dataset columns: {len(return_data.columns)}")

#train/test split
    return_file_path = (
        f"{paths_config['processed_data']}/return_dataset.parquet"
    )

#Pipeline (5): Train/Test Split
    training_data, test_data = split_return_dataset(
        input_file_path=return_file_path,
        output_directory= paths_config["processed_data"],
        train_fraction=0.80 #This means 80% of the available dates will be used for training., The remaining 20% will be used for testing.
    )

    print("\nTrain/Test data split completed.")
    print(f"Training rows: {len(training_data)}")
    print(f"Test rows: {len(test_data)}")

#Pipeline (6): Train Linear Regression
    model = train_linear_return_model(
        training_file_path=(
            f"{paths_config['processed_data']}/training_data.parquet"
        ),
        output_directory="outputs/models"
    )

#Linear model on training data
    print("\nModel training completed.")

#Pipeline (7): Predict next-day returns on test data
    prediction_results = predict_next_day_returns(
        model_file_path="outputs/models/linear_return_model.joblib",
        test_file_path=(
            f"{paths_config['processed_data']}/test_data.parquet"
        ),
        output_directory="outputs/predictions"
    )

#Linear model on test data
    print("\nPrediction generation completed.")
    print(f"Predictions generated: {len(prediction_results)}\n")
    #print(prediction_results.head(20))

#Pipeline (8): Calculate the Information coefficient
    mean_daily_ic = calculate_information_coefficient(
        prediction_file_path=(
            "outputs/predictions/prediction_results.parquet"
        ),
        output_directory="outputs/metrics"
    )
#Information Coefficient
    print("\nInformation Coefficient evaluation completed.")
    print(f"Mean Daily IC: {mean_daily_ic:.6f}")

if __name__ == "__main__":
    main()
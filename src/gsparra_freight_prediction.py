from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

def output_processing(input_load_id : pd.DataFrame, output_predictions : pd.DataFrame, output_file_name : str) -> None:
    output_data_frame = pd.DataFrame({'load_id': input_load_id, 'predicted_rate': output_predictions})
    output_data_frame.to_csv(output_file_name, index=False)

def rf_model_testing(x_test : pd.DataFrame, rf_model : RandomForestRegressor) -> pd.DataFrame:    
    # RF model testing
    return rf_model.predict(x_test)

def rf_model_training(x_train : pd.DataFrame, y_train : pd.DataFrame ) -> RandomForestRegressor:
    rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=24,         
    min_samples_leaf=10,  
    random_state=42,
    n_jobs=-1
    )
    # RF model training
    rf_model.fit(x_train, y_train)

    return rf_model

def data_preprocessing(input_data_frame: pd.DataFrame) -> pd.DataFrame:
    # Shiping date information converted to numerical values
    input_data_frame['date'] = pd.to_datetime(input_data_frame['date'])
    input_data_frame['month'] = input_data_frame['date'].dt.month
    
    features = [
        'distance', 'weight', 'market_index', 'quote_signal', 'month', 
        'pickup_lat', 'pickup_lon', 'delivery_lat', 'delivery_lon', 'equipment']
    input_x = pd.get_dummies(input_data_frame[features], columns=['equipment'], drop_first=True)
    input_x['dist_Flatbed'] = input_x['distance'] * input_x['equipment_Flatbed']
    input_x['dist_Reefer'] = input_x['distance'] * input_x['equipment_Reefer']

    return input_x, input_data_frame['load_id']

def feature_extraction(input_data_frame: pd.DataFrame) -> pd.DataFrame:   
    input_x, _ = data_preprocessing(input_data_frame)
    output_y = input_data_frame['posted_rate']

    return input_x, output_y

def prediction_setup(csv_name : str, test_size : float) -> pd.DataFrame:
    file_name = Path(path_setup() + csv_name)
    input_x, output_y = feature_extraction(pd.read_csv(file_name))

    return train_test_split(input_x, output_y, test_size=test_size, random_state=42)

def path_setup() -> str:
    # Data directory
    base_dir = os.getcwd()

    return base_dir + '/data/'

def validation_process(input_csv_name : str, output_csv_name : str, rf_model : RandomForestRegressor) -> pd.DataFrame:
    input_file_name = Path(path_setup() + input_csv_name)
    output_file_name = Path(path_setup() + output_csv_name)

    input_x, input_load_id = data_preprocessing(pd.read_csv(input_file_name))
    output_predictions = rf_model_testing(input_x, rf_model)   

    output_processing(input_load_id, output_predictions, output_csv_name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict freight rates using Random Forest Regressor."
    )
    parser.add_argument("--input_data_file", help="CSV with train-test data.", default="train-test.csv")
    parser.add_argument(
        "--validation_file", help="CSV with validation data.", default="validation.csv")
    parser.add_argument("--output_file", default="validation-predictions.csv")
    parser.add_argument("--test_size", default=0.2)
    args = parser.parse_args()
    # RF model training and testing
    x_train, x_test, y_train, y_test = prediction_setup(args.input_data_file, args.test_size)
    rf_model  = RandomForestRegressor()
    rf_model = rf_model_training(x_train, y_train)
    rf_predictions = rf_model_testing(x_test, rf_model)
    print("R2 score of the RF model is ", r2_score(y_test, rf_predictions))
    # RF model validation
    output_predictions = validation_process(args.validation_file, args.output_file, rf_model)
    


if __name__ == "__main__":
    main()
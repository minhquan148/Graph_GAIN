# coding=utf-8

import os
import pandas as pd


def preprocess_breast():
    input_path = "../data/breast+cancer+wisconsin+diagnostic/wdbc.data"
    output_path = "data/breast.csv"

    print("Current working directory:", os.getcwd())

    if not os.path.exists(input_path):
        raise FileNotFoundError("Cannot find: " + input_path)

    # Load original WDBC data
    df = pd.read_csv(input_path, header=None)

    # Column 0 = ID
    # Column 1 = Diagnosis label (M/B)
    # Drop both, keep only 30 numerical features
    df = df.drop(columns=[0, 1])

    # Convert all features to float
    df = df.astype(float)

    # Save raw numeric CSV for GAIN
    # GAIN/utils.py will normalize internally for RMSE/MAE
    df.to_csv(output_path, index=False)

    print("Breast Cancer preprocessing finished.")
    print("Final shape:", df.shape)
    print("Saved to:", os.path.abspath(output_path))


if __name__ == "__main__":
    preprocess_breast()
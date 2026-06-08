# coding=utf-8

import os
import pandas as pd


def preprocess_breast():
    input_path = "../data/breast+cancer+wisconsin+diagnostic/wdbc.data"
    output_x_path = "data/breast.csv"
    output_y_path = "data/breast_label.csv"

    print("Current working directory:", os.getcwd())

    if not os.path.exists(input_path):
        raise FileNotFoundError("Cannot find: " + input_path)

    # Load original WDBC data
    df = pd.read_csv(input_path, header=None)

    # Column 0 = ID
    # Column 1 = Diagnosis label: M = malignant, B = benign
    y = df[1].map({
        "B": 0,
        "M": 1
    })

    if y.isnull().sum() > 0:
        raise ValueError("Some diagnosis labels could not be encoded.")

    # Drop ID and Diagnosis, keep only 30 numerical features
    X = df.drop(columns=[0, 1])

    # Convert all features to float
    X = X.astype(float)
    y = y.astype(int)

    # Save features and labels
    X.to_csv(output_x_path, index=False)
    y.to_csv(output_y_path, index=False, header=["diagnosis"])

    print("Breast Cancer preprocessing finished.")
    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)
    print("Saved features to:", os.path.abspath(output_x_path))
    print("Saved labels to:", os.path.abspath(output_y_path))


if __name__ == "__main__":
    preprocess_breast()
# coding=utf-8

import os
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def preprocess_adult():
    """
    Preprocess UCI Adult dataset for GAIN + Random Forest evaluation.

    Input:
        data/adult/adult.data
        data/adult/adult.test

    Output:
        data/adult.csv        -> features only, numeric, for GAIN
        data/adult_label.csv  -> income label, for Random Forest
    """

    train_path = "data/adult/adult.data"
    test_path = "data/adult/adult.test"

    output_x_path = "data/adult.csv"
    output_y_path = "data/adult_label.csv"

    print("Current working directory:", os.getcwd())

    if not os.path.exists(train_path):
        raise FileNotFoundError("Cannot find: " + train_path)

    if not os.path.exists(test_path):
        raise FileNotFoundError("Cannot find: " + test_path)

    column_names = [
        "age",
        "workclass",
        "fnlwgt",
        "education",
        "education_num",
        "marital_status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "capital_gain",
        "capital_loss",
        "hours_per_week",
        "native_country",
        "income"
    ]

    # Load adult.data
    train_df = pd.read_csv(
        train_path,
        header=None,
        names=column_names,
        skipinitialspace=True,
        na_values="?"
    )

    # Load adult.test
    # The first line is not data, so skiprows=1
    test_df = pd.read_csv(
        test_path,
        header=None,
        names=column_names,
        skiprows=1,
        skipinitialspace=True,
        na_values="?"
    )

    # In adult.test, labels are like <=50K. and >50K.
    # Remove the dot.
    test_df["income"] = test_df["income"].astype(str).str.replace(".", "", regex=False)

    # Combine train + test
    df = pd.concat([train_df, test_df], ignore_index=True)

    # Remove rows with unknown values
    df = df.dropna()

    # Encode income label
    df["income"] = df["income"].map({
        "<=50K": 0,
        ">50K": 1
    })

    # Safety check
    if df["income"].isnull().sum() > 0:
        raise ValueError("Some income labels could not be encoded. Check income values.")

    # Separate features and label
    y = df["income"].astype(int)
    X = df.drop(columns=["income"])

    # Encode categorical feature columns
    categorical_cols = [
        "workclass",
        "education",
        "marital_status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native_country"
    ]

    for col in categorical_cols:
        encoder = LabelEncoder()
        X[col] = encoder.fit_transform(X[col].astype(str))

    # Convert all features to float
    X = X.astype(float)

    # Save features and labels
    X.to_csv(output_x_path, index=False)
    y.to_csv(output_y_path, index=False, header=["income"])

    print("Adult preprocessing finished.")
    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)
    print("Saved features to:", os.path.abspath(output_x_path))
    print("Saved labels to:", os.path.abspath(output_y_path))


if __name__ == "__main__":
    preprocess_adult()
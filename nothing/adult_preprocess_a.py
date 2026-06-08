# coding=utf-8

import pandas as pd
from sklearn.preprocessing import LabelEncoder


def preprocess_adult():
    column_names = [
        "age", "workclass", "fnlwgt", "education", "education_num",
        "marital_status", "occupation", "relationship", "race", "sex",
        "capital_gain", "capital_loss", "hours_per_week",
        "native_country", "income"
    ]

    train_df = pd.read_csv(
        "data/adult/adult.data",
        header=None,
        names=column_names,
        skipinitialspace=True,
        na_values="?"
    )

    test_df = pd.read_csv(
        "data/adult/adult.test",
        header=None,
        names=column_names,
        skiprows=1,
        skipinitialspace=True,
        na_values="?"
    )

    test_df["income"] = test_df["income"].astype(str).str.replace(".", "", regex=False)

    df = pd.concat([train_df, test_df], ignore_index=True)
    df = df.dropna()
    df = df.drop(columns=["income"])

    categorical_cols = [
        "workclass", "education", "marital_status", "occupation",
        "relationship", "race", "sex", "native_country"
    ]

    for col in categorical_cols:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col].astype(str))

    df = df.astype(float)

    df.to_csv("data/adult.csv", index=False)

    print("Adult preprocessing finished.")
    print("Final shape:", df.shape)
    print("Saved to: data/adult.csv")


if __name__ == "__main__":
    preprocess_adult()
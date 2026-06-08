# coding=utf-8

import os
import pandas as pd


def preprocess_spam():
    input_path = "../data/spambase/spambase.data"
    output_x_path = "data/spam.csv"
    output_y_path = "data/spam_label.csv"

    print("Current working directory:", os.getcwd())

    if not os.path.exists(input_path):
        raise FileNotFoundError("Cannot find: " + input_path)

    df = pd.read_csv(input_path, header=None)

    # Last column = spam label
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1].astype(int)

    X = X.astype(float)

    X.to_csv(output_x_path, index=False)
    y.to_csv(output_y_path, index=False, header=["spam"])

    print("Spam preprocessing finished.")
    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)
    print("Saved features to:", os.path.abspath(output_x_path))
    print("Saved labels to:", os.path.abspath(output_y_path))


if __name__ == "__main__":
    preprocess_spam()
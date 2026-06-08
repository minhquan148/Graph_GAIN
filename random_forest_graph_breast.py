import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# ==========================
# Choose Graph-GAIN imputed file
# ==========================

imputed_file = "results/graph_breast_miss_0_5_imputed.csv"

# ==========================
# Load imputed features
# ==========================

X = pd.read_csv(
    imputed_file,
    header=None
)

# ==========================
# Load labels
# ==========================

y = pd.read_csv(
    "data/breast_label.csv"
)

y = y["diagnosis"]

# ==========================
# Split dataset
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================
# Train Random Forest
# ==========================

clf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

clf.fit(
    X_train,
    y_train
)

# ==========================
# Predict
# ==========================

pred = clf.predict(
    X_test
)

# ==========================
# Evaluate
# ==========================

acc = accuracy_score(
    y_test,
    pred
)

print()
print("Random Forest Accuracy: {:.6f}".format(acc))
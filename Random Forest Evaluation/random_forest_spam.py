import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


imputed_file = "results/attn_spam_miss_0_5_imputed.csv"

X = pd.read_csv(imputed_file, header=None)

y = pd.read_csv("data/spam_label.csv")
y = y["spam"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

clf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

clf.fit(X_train, y_train)

pred = clf.predict(X_test)

acc = accuracy_score(y_test, pred)

print()
print("Random Forest Accuracy: {:.6f}".format(acc))
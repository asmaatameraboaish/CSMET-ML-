import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

df = pd.read_csv("autism_screening_adult.csv")
print("rows:", len(df))
print(df["Class/ASD"].value_counts())

cols = [f"A{i}_Score" for i in range(1, 11)] + ["age"]
X = df[cols].copy()
X["age"] = X["age"].fillna(X["age"].median())
y = (df["Class/ASD"] == "YES").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("train:", len(X_train), "test:", len(X_test))

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("accuracy:", round(accuracy_score(y_test, pred), 3))
print("f1:", round(f1_score(y_test, pred), 3))
print(classification_report(y_test, pred, target_names=["NO", "YES"]))

cm = confusion_matrix(y_test, pred)
print(cm)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(4, 3.4))
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["NO", "YES"])
ax.set_yticklabels(["NO", "YES"])
ax.set_xlabel("predicted")
ax.set_ylabel("actual")
ax.set_title("confusion matrix")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("saved confusion_matrix.png")

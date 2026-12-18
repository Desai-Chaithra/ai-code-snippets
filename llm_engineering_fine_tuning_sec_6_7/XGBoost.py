"""
XGBoot(Extreme gradient boosting) is an ensemble algorithm
that builds decision trees sequentially. Each new tries to correct
made by previous trees

Random Forest - Builds trees independently
XGBoost - Builds trees sequentially improving previous trees
"""

from xgboost import XGBClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X,y = load_iris(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    objective="multi:softprob",
    eval_metric="mlogloss"
)


model.fit(X_train, y_train)
predictions = model.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, predictions)}")
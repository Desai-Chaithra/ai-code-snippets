"""
Random forst is an ensemble learning alogrithm that combines
multiple decision trees to produce a more accurate prediction

- classification: Uses majority voting
- regression: uses the average of predictions
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

## deifning the dataset
X, y = load_iris(return_X_y=True)

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

# training
model.fit(X_train, y_train)

# prediciotn
predictions = model.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, predictions)}")
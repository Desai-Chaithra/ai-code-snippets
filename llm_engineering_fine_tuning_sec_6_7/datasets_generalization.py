"""
1. Datasets: dividing data into train, validation, and test sets for model training and evaluation.
2. Training Loop: A model makes predictiosn, computes loss against ground truth, calculates gradients, and updates weights over epochs/batches
3. Generalization: Bridging the gap between training accuracy and validation/test accuracy using techniques like regularization, early stopping, cross-validatiion,
and proper feature scaling.
"""

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StadanrdScaler

# create sample dataset
X, y = make_classification(n_samples=500, n_features=6, random_state=42)

# split into train 80% and test 20%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_dixe=0.2, random_state=42)

# bundle scaling + model so scaling never leaks from test data
model=make_pipeline(StadanrdScaler(), LogisticRegression())

# cehck generalization across 5 folds of training data
cv_scores = cross_val_score(model, X_train, y_train, cv=5)
cv_scores = cross_val_score(model, X_train, y_train, cv=5)
print("5-fold CV accuracy:", round(cv_scores.mean(), 3))

# 5. Fit on full training set and check unseen test set once
model.fit(X_train, y_train)
print("Test accuracy:", round(model.score(X_test, y_test), 3))
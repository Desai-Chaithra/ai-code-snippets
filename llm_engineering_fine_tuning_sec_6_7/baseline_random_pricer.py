"""
Building a simple pricing baseline that predicts product
prices without learning complex relationships

implementation
- Random pricer using numpy
- mean baseline using DummyRegressor
- Median baseline using DummyRegressor
"""

import pandas as pd 
import numpy as np 

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

## create the dataset
data={
    "product":["A","B","C","D","E",
               "F","G","H","I","J"],
    "actual_price":[100, 200, 300, 400, 500,
                    600, 700, 800, 900, 1000]
}


df=pd.DataFrame(data)

# separate features and target
X = df[["actual_price"]]
# print(X)
y=df["actual_price"]
print(y)

# split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Random Pricer
random_predictions = np.random.uniform(
    100, 1000, size=len(y_test)
)

# mean baseline
mean_model=DummyRegressor(strategy="mean")
mean_model.fit(X_train,y_train)

mean_predictions=mean_model.predict(X_test)

# median baseline
median_model=DummyRegressor(strategy="median")
median_model.fit(X_train, y_train)

median_predictions=median_model.predict(X_test)


# Evaluate models
print("Random Pricer MAE:",
      mean_absolute_error(y_test, random_predictions))

print("Mean Baseline MAE:",
      mean_absolute_error(y_test, mean_predictions))

print("Median Baseline MAE:",
      mean_absolute_error(y_test, median_predictions))

# 8. Display predictions
results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Random Price": random_predictions,
    "Mean Prediction": mean_predictions,
    "Median Prediction": median_predictions
})

print("\nPrediction Results:")
print(results)


"""
npm.random.uniform(100,1000) generates a random price b/w 100 and 1000
DummyRegressor(strategy="mean") predicts the average training price
DummyRegressor(strategy="median") predicts the median training price
MAE compares predicted prices against actual prices. Lower MAE means lower prediction error
"""


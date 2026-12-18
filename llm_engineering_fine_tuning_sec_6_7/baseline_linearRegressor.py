"""
Build a linear regression model that learns from input
features and predicts a numerical value

we'll use a house-price prediction example

input features are:
- area
- number of bedrooms
- house age
- target house price
"""

import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# create dataset
data={
     "area": [800, 1000, 1200, 1400, 1600,
             1800, 2000, 2200, 2400, 2600,
             2800, 3000, 3200, 3400, 3600],

    "bedrooms": [1, 2, 2, 2, 3,
                 3, 3, 3, 4, 4,
                 4, 4, 5, 5, 5],

    "age": [10, 8, 7, 6, 5,
            4, 3, 8, 6, 5,
            4, 3, 2, 5, 2],

    "price": [15, 20, 23, 27, 32,
              35, 40, 42, 48, 52,
              57, 62, 68, 72, 80]

}

df=pd.DataFrame(data)

# separate features and target
X = df[["area", "bedrooms","age"]]
y = df["price"]

# split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# create baseline model
baseline=DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)

baseline_predictions=baseline.predict(X_test)

# create linear regressor model
model=LinearRegression()

model.fit(X_train, y_train)

predictions=model.predict(X_test)


# 8. Evaluate baseline
print("BASELINE MODEL")
print("MAE:", mean_absolute_error(y_test, baseline_predictions))
print("MSE:", mean_squared_error(y_test, baseline_predictions))
print("R2:", r2_score(y_test, baseline_predictions))

# 9. Evaluate Linear Regression
print("\nLINEAR REGRESSION")
print("MAE:", mean_absolute_error(y_test, predictions))
print("MSE:", mean_squared_error(y_test, predictions))
print("R2:", r2_score(y_test, predictions))

# 10. Display model attributes
print("\nMODEL ATTRIBUTES")
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)

# 11. Predict price for a new house
new_house = pd.DataFrame({
    "area": [2000],
    "bedrooms": [3],
    "age": [5]
})

new_prediction = model.predict(new_house)

print("\nPredicted House Price:", new_prediction[0])
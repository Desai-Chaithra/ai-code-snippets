"""
Before building complex AI/ML models, we build simple models
to establish a performance benchmark. These are called baseline models.

- Traditional ML algos are used to predict outcomes based on historical data.

Linear regression - predict continuous values
decision tree - make predictions using decision rules
random forest - combine multiple decision trees
XGBoost - high-performance gradient boosting
KNN - predict based on nearest data points

Basic workflow:

Dataset(X, y) -> Train-Test-Split -> Train ML models -> Make predictions -> Evaluate performance (MAE, MSE, R^2)
"""
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error

# create sample dataset
data = {

    "area": [1000,2000,1500,7800,2340,
             1234,4500,5600,7890,1250],
    "bedrooms":[2,1,3,4,5,5,6,7,3,3],
    "price":[20,25,24,67,89,65,15,43,80,67]
}

df = pd.DataFrame(data)

# separate input features(X) and target(y)
X = df[["area", "bedrooms"]]
y = df["price"]

# split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# traiditional ML - Linear Regression
model1 = LinearRegression()
model1.fit(X_train, y_train)

pred1=model1.predict(X_test)

# XGBoost 
model2 = XGBRegressor(
    n_estimators=100,
    max_depth=3,
    random_state=42
)

model2.fit(X_train, y_train)
pred2=model2.predict(X_test)

# evaluate both models
print("Linear Regression MAE:", mean_absolute_error(y_test, pred1))

print("XGBoost MAE:", mean_absolute_error(y_test, pred2))
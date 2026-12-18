
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error

# 1. Dataset
data = {
    "demand": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
    "stock": [100, 90, 80, 70, 60, 50, 40, 30, 20, 10],
    "competitor_price": [120, 130, 140, 150, 160,
                         170, 180, 190, 200, 210],
    "actual_price": [110, 125, 135, 145, 155,
                     165, 175, 185, 195, 205]
}

df = pd.DataFrame(data)

# 2. Features and target
X = df[["demand", "stock", "competitor_price"]]
y = df["actual_price"]

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Random pricing
rng = np.random.default_rng(42)

random_prices = rng.uniform(
    y_train.min(), y_train.max(), size=len(y_test)
)

# 5. Mean baseline
model = DummyRegressor(strategy="mean")
model.fit(X_train, y_train)

mean_prices = model.predict(X_test)

# 6. Evaluate
print("Random Pricer MAE:",
      mean_absolute_error(y_test, random_prices))

print("Mean Baseline MAE:",
      mean_absolute_error(y_test, mean_prices))
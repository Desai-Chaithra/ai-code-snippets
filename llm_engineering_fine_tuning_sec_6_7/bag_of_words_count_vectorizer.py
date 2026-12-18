"""
What is Bag of Words ?
- It is an NLP technoque that converts text into numerical
features so that ML algorithms can understand and process text

for example:
- sentence1: I love machine learning
- sentence2: I love artificial intelligence

The vocabulary becomes:
["I","love","machine","learning","artificial","Intelligence"]

each sentence is converted into a numerical vector based on word counts

What is CountVectorizer?
- It is a Scikit-learn class that:
1. extracts unique words from text
2. creates a vocabulary
3. converts sentences into numerical words-count vectors

text to numerical representation:

"I love machine learning"
            |
            V
       [1,1,1,1,0,0]
"""


import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# create dataset
data = {
    "review": [
        "excellent product love it",
        "very good product",
        "amazing quality and service",
        "I love this product",
        "product is wonderful",
        "terrible product bad quality",
        "very bad experience",
        "poor quality waste of money",
        "I hate this product",
        "not good very disappointing",
        "excellent quality amazing",
        "bad product not worth it",
        "wonderful experience love it",
        "poor service and bad quality",
        "really good and excellent product",
        "disappointed with this product"
    ],

    "rating": [
        5, 4, 5, 5, 5, 1, 2, 1,
        1, 2, 5, 1, 5, 1, 5, 2
    ]
}

df=pd.DataFrame(data)

# separate text and target
X=df["review"]
y=df["rating"]

# split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# convert text into vectors
vectorizer = CountVectorizer()

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.fit_transform(X_test)

# create linear regression model
model=LinearRegression()

# train model
model.fit(X_train_vectorized, y_train)

# make predictions
predictions=model.predict(X_test_vectorized)

# evaluate 
print(f"MAE: {mean_absolute_error(y_test, predictions)}")
print(f"R2: {r2_score(y_test, predictions)}")

# 9. Display vocabulary
print("\nVocabulary:")
print(vectorizer.get_feature_names_out())

# 10. Display numerical representation
print("\nBag of Words:")
print(X_train_vectorized.toarray())

# 11. Predict a new review
new_review = ["excellent product amazing quality"]

new_vector = vectorizer.transform(new_review)

new_prediction = model.predict(new_vector)

print("\nPredicted Rating:", new_prediction[0])

import pandas as pd
import time
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

train = pd.read_csv("train.csv")
dev = pd.read_csv("dev.csv")

# Convert messages into word count vectors
vectorizer = CountVectorizer()

# Train the model
start = time.perf_counter()

X_train = vectorizer.fit_transform(train["message"])

model = MultinomialNB(alpha=1.0)
model.fit(X_train, train["label"])

end = time.perf_counter()
training_time = end - start

# Make predictions on the validation set
start = time.perf_counter()

X_dev = vectorizer.transform(dev["message"])
predictions = model.predict(X_dev)

end = time.perf_counter()

# Evaluate the model
print("Naive Bayes classifier")
print("Accuracy:", accuracy_score(dev["label"], predictions))
print(classification_report(dev["label"], predictions,
                            target_names=["ham", "spam"]))

print("Training time:", training_time, "seconds")
print("Prediction time:", end - start, "seconds")
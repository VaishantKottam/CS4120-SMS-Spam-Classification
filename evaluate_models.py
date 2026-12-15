
import pandas as pd
import re
import time
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

torch.manual_seed(42)

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")


# Display evaluation results
def evaluate(name, predictions, training_time, prediction_time):
    print("\n" + name)
    print("Accuracy:", accuracy_score(test["label"], predictions))
    print(classification_report(
        test["label"], predictions,
        target_names=["ham", "spam"]
    ))
    print("Confusion matrix:")
    print(confusion_matrix(test["label"], predictions))
    print("Training time:", training_time)
    print("Prediction time:", prediction_time)


# Model 1: Keyword-based classifier
spam_words = {
    "free", "win", "winner", "prize", "claim",
    "urgent", "cash", "reward", "offer", "guaranteed",
    "congratulations", "awarded", "exclusive",
    "voucher", "unsubscribe"
}


def predict(message):
    words = re.findall(r"\b\w+\b", message.lower())

    for word in words:
        if word in spam_words:
            return 1

    return 0


start = time.perf_counter()
predictions = test["message"].apply(predict)
prediction_time = time.perf_counter() - start

evaluate("Keyword-based classifier",
         predictions, 0, prediction_time)


# Model 2: Naive Bayes
vectorizer = CountVectorizer()

start = time.perf_counter()

X_train = vectorizer.fit_transform(train["message"])
model = MultinomialNB(alpha=1.0)
model.fit(X_train, train["label"])

training_time = time.perf_counter() - start

start = time.perf_counter()

X_test = vectorizer.transform(test["message"])
predictions = model.predict(X_test)

prediction_time = time.perf_counter() - start

evaluate("Naive Bayes classifier",
         predictions, training_time, prediction_time)


# Model 3: Feedforward neural network
class NeuralClassifier(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.hidden = nn.Linear(input_size, 64)
        self.relu = nn.ReLU()
        self.output = nn.Linear(64, 2)

    def forward(self, x):
        x = self.relu(self.hidden(x))
        return self.output(x)


vectorizer = CountVectorizer()

start = time.perf_counter()

X_train = vectorizer.fit_transform(train["message"])
X_train = torch.tensor(X_train.toarray(), dtype=torch.float32)
y_train = torch.tensor(train["label"].values, dtype=torch.long)

model = NeuralClassifier(X_train.shape[1])

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fcn = nn.CrossEntropyLoss()

model.train()

for epoch in range(10):
    order = torch.randperm(len(X_train))

    for i in range(0, len(X_train), 32):
        batch = order[i:i + 32]

        optimizer.zero_grad()
        outputs = model(X_train[batch])
        loss = loss_fcn(outputs, y_train[batch])
        loss.backward()
        optimizer.step()

training_time = time.perf_counter() - start

model.eval()

start = time.perf_counter()

X_test = vectorizer.transform(test["message"])
X_test = torch.tensor(X_test.toarray(), dtype=torch.float32)

with torch.no_grad():
    outputs = model(X_test)
    predictions = torch.argmax(outputs, dim=1).numpy()

prediction_time = time.perf_counter() - start

evaluate("Feedforward Neural Network",
         predictions, training_time, prediction_time)


# Error analysis for the neural network
errors = test.copy()
errors["predicted"] = predictions

incorrect = errors[errors["label"] != errors["predicted"]]

print("\nNeural Network Misclassified Messages:")

for _, row in incorrect.iterrows():
    print("\nMessage:", row["message"])
    print("Actual:", "spam" if row["label"] == 1 else "ham")
    print("Predicted:", "spam" if row["predicted"] == 1 else "ham")



import pandas as pd
import time
import torch
import torch.nn as nn
from torch import optim
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report, accuracy_score

torch.manual_seed(42)

train = pd.read_csv("train.csv")
dev = pd.read_csv("dev.csv")


# Feedforward neural network
class NeuralClassifier(nn.Module):
    def __init__(self, input_size):
        super().__init__()

        self.hidden = nn.Linear(input_size, 64)
        self.relu = nn.ReLU()
        self.output = nn.Linear(64, 2)

    def forward(self, x):
        x = self.relu(self.hidden(x))
        return self.output(x)


# Convert messages into word count vectors
vectorizer = CountVectorizer()

start = time.perf_counter()

X_train = vectorizer.fit_transform(train["message"])

X_train = torch.tensor(
    X_train.toarray(), dtype=torch.float32
)

y_train = torch.tensor(
    train["label"].values, dtype=torch.long
)

model = NeuralClassifier(X_train.shape[1])

optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fcn = nn.CrossEntropyLoss()

num_epochs = 10
batch_size = 32

# Train the model
model.train()

for epoch in range(num_epochs):
    total_loss = 0.0
    order = torch.randperm(len(X_train))

    for i in range(0, len(X_train), batch_size):
        batch = order[i:i + batch_size]

        optimizer.zero_grad()

        outputs = model(X_train[batch])
        loss = loss_fcn(outputs, y_train[batch])

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print("Epoch", epoch + 1, "Loss:", total_loss)

training_time = time.perf_counter() - start

# Make predictions on the validation set
model.eval()

start = time.perf_counter()

X_dev = vectorizer.transform(dev["message"])

X_dev = torch.tensor(
    X_dev.toarray(), dtype=torch.float32
)

with torch.no_grad():
    outputs = model(X_dev)
    predictions = torch.argmax(outputs, dim=1).numpy()

prediction_time = time.perf_counter() - start

# Evaluate the model
print("Feedforward Neural Network")
print("Accuracy:", accuracy_score(dev["label"], predictions))

print(classification_report(
    dev["label"], predictions,
    target_names=["ham", "spam"]
))

print("Training time:", training_time, "seconds")
print("Prediction time:", prediction_time, "seconds")

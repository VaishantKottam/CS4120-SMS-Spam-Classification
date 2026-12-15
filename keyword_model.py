import pandas as pd
import re
import time
from sklearn.metrics import classification_report, accuracy_score

dev = pd.read_csv("dev.csv")

# Common words associated with spam messages
spam_words = {
    "free", "win", "winner", "prize", "claim",
    "urgent", "cash", "reward", "offer", "guaranteed",
    "congratulations", "awarded", "exclusive",
    "voucher", "unsubscribe"
}

# Predict spam if a message contains a spam keyword
def predict(message):
    words = re.findall(r"\b\w+\b", message.lower())

    for word in words:
        if word in spam_words:
            return 1

    return 0

# Evaluate on the validation set
start = time.perf_counter()
predictions = dev["message"].apply(predict)
end = time.perf_counter()

print("Keyword-based classifier")
print("Accuracy:", accuracy_score(dev["label"], predictions))
print(classification_report(dev["label"], predictions,
                            target_names=["ham", "spam"]))
print("Prediction time:", end - start, "seconds")
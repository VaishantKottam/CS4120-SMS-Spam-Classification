
import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs("plots", exist_ok=True)

models = ["Keyword", "Naive Bayes", "Neural Network"]

accuracy = [92.44, 98.45, 98.45]
precision = [0.79, 0.97, 1.00]
recall = [0.53, 0.91, 0.88]
f1 = [0.64, 0.94, 0.93]

training_time = [0, 0.0808, 5.6771]
prediction_time = [0.0081, 0.0080, 0.0278]


plt.figure(figsize=(7, 5))
plt.bar(models, accuracy)
plt.ylabel("Accuracy (%)")
plt.title("Test Accuracy Comparison")
plt.ylim(0, 105)

for i, value in enumerate(accuracy):
    plt.text(i, value + 1, str(value) + "%", ha="center")

plt.tight_layout()
plt.savefig("plots/accuracy.png", dpi=300)
plt.close()


x = np.arange(len(models))
width = 0.25

plt.figure(figsize=(8, 5))
plt.bar(x - width, precision, width, label="Precision")
plt.bar(x, recall, width, label="Recall")
plt.bar(x + width, f1, width, label="F1-score")

plt.xticks(x, models)
plt.ylabel("Score")
plt.title("Spam Classification Performance")
plt.ylim(0, 1.1)
plt.legend()
plt.tight_layout()
plt.savefig("plots/spam_metrics.png", dpi=300)
plt.close()


plt.figure(figsize=(7, 5))
plt.bar(models, training_time)
plt.ylabel("Time (seconds)")
plt.title("Automated Training Time Comparison")
plt.tight_layout()
plt.savefig("plots/training_time.png", dpi=300)
plt.close()


plt.figure(figsize=(7, 5))
plt.bar(models, prediction_time)
plt.ylabel("Time (seconds)")
plt.title("Prediction Time Comparison")
plt.tight_layout()
plt.savefig("plots/prediction_time.png", dpi=300)
plt.close()



matrices = [
    [[443, 9], [30, 34]],
    [[450, 2], [6, 58]],
    [[452, 0], [8, 56]]
]

for name, matrix in zip(models, matrices):
    plt.figure(figsize=(5, 4))
    plt.imshow(matrix, cmap="Blues", vmin=0, vmax=452)
    plt.colorbar()

    for i in range(2):
        for j in range(2):
            plt.text(j, i, matrix[i][j],
                     ha="center", va="center",
                     color="white" if matrix[i][j] > 226
                     else "black")

    plt.xticks([0, 1], ["Ham", "Spam"])
    plt.yticks([0, 1], ["Ham", "Spam"])
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title(name + " Confusion Matrix")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig("plots/" + filename + "_matrix.png", dpi=300)
    plt.close()

print("All plots saved successfully.")

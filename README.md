# SMS Spam Classification

CS4120 - Natural Language Processing

Author: Vaishant Reddy Kottam

## About the Project

For this project, I compared three different approaches to
SMS spam classification:

- Keyword-based classifier
- Multinomial Naive Bayes
- Feedforward Neural Network

I compared the models based on their performance,
computational efficiency and interpretability.

## Dataset

I used the UCI SMS Spam Collection dataset:

https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Download and extract the SMSSpamCollection file into
the project folder if it is not already present.

## Requirements

I used Python 3.12 along with pandas, NumPy, scikit-learn,
PyTorch and Matplotlib.

To install the required packages, run:

    python -m pip install -r requirements.txt

## How to Run

First, explore and preprocess the dataset:

python explore_data.py
python preprocess.py

Run the three models on the validation set:

python keyword_model.py
python naive_bayes.py
python neural_model.py

To evaluate the models on the test set, run:

python evaluate_models.py

To generate the graphs, run:

python plot_results.py

The graphs are saved in the plots folder and are based
on my recorded test results. Execution times may vary.

## Results

| Model | Test Accuracy |
| Keyword-based | 92.44% |
| Naive Bayes | 98.45% |
| Neural Network | 98.45% |

Overall, I found Naive Bayes to provide the best balance
between performance and computational efficiency.
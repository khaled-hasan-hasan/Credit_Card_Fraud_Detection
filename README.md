# Credit card fraud detection

Four models compared on a dataset where 492 of about 284,800 transactions are fraud (0.17%). A small neural network did best on unseen data: it caught 80 of 97 frauds with 11 false alarms.

Accuracy is not reported. A model that never flags fraud would still be right 99.8% of the time.

## Results

Scores for the fraud class on the test split, which no model saw during training:

| Model | Precision | Recall | F1 | PR AUC | Frauds caught | False alarms |
| --- | --- | --- | --- | --- | --- | --- |
| **Neural network** | 0.88 | 0.82 | **0.85** | 0.87 | 80 of 97 | 11 |
| Random forest | 0.82 | 0.85 | 0.83 | 0.84 | 82 of 97 | 18 |
| Logistic regression | 0.79 | 0.82 | 0.81 | 0.70 | 80 of 97 | 21 |
| Linear discriminant analysis | 0.78 | 0.79 | 0.79 | 0.75 | 77 of 97 | 22 |

Random forest caught two more frauds but raised seven more false alarms. Which one is better depends on what a missed fraud costs against a blocked customer.

On the validation split the neural network and random forest were level, with F1 of 0.86 and 0.87.

## Data

The public credit card fraud dataset: 28 anonymised features (`V1` to `V28`), plus time and amount.

| Split | Rows | Fraud |
| --- | --- | --- |
| Train | 170,884 | 305 |
| Validation | 56,960 | 90 |
| Test | 56,960 | 97 |

## How it works

- Features are scaled with `RobustScaler`, fitted on the training split only.
- Random forest and logistic regression use class weights of 0.2 and 0.8 instead of resampling.
- The neural network is scikit-learn's `MLPClassifier` with layers of 128 and 64.
- Settings live in `config/`, so a run changes without touching the code.

## Run it

```bash
git clone https://github.com/khaled-hasan-hasan/Credit_Card_Fraud_Detection.git
cd Credit_Card_Fraud_Detection
pip install -r requirements.txt
python credit_faud_train.py   # trains the models, saves them under models/<date>/
python evaluate_test.py       # prints the table above
```

## Limits

- The test split has 97 frauds, so a gap of 0.02 in F1 between two models is small.
- Plots in `models/` folders from 2025 have precision and recall swapped at the default threshold. The bug in `credit_fraud_utils_eval.py` is fixed, and new runs plot them correctly. F1 was not affected.
- `focal_loss.py` holds a separate PyTorch network with focal loss. It is an experiment with no recorded score here.
- A voting ensemble is in the code but is not part of the results.

## Contact

Khaled Hasan · [smartdatavisions.online](https://smartdatavisions.online) · [LinkedIn](https://www.linkedin.com/in/khaled-hasan-abdo)

"""Score the most recently trained models on the test split.

Run credit_faud_train.py first. This script loads the newest
models/<date>/trained_models.pkl and prints one row per model.
"""
import glob

import joblib
from sklearn.metrics import (auc, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score)

from credit_fraud_utils_data import load_data, load_test, scale_data
from credit_fraud_utils_helper import load_config

MODELS = {
    "Neural_Network": "Neural network",
    "Random_forest": "Random forest",
    "Logistic_Regression": "Logistic regression",
    "lda": "Linear discriminant analysis",
}
UNSCALED = {"Random_forest"}  # trained on raw features


def main():
    config = load_config("config/config.yml")
    X_train, _, _, _ = load_data(config)
    X_test, y_test = load_test(config)
    # The scaler is fitted on the training split only.
    _, X_test_scaled = scale_data(X_train, X_test, config["preprocessing"]["scaler_type"])

    path = sorted(glob.glob("models/*/trained_models.pkl"))[-1]
    trained = joblib.load(path)
    print(f"Models: {path}\n")
    print(f"{'Model':30}{'Precision':>10}{'Recall':>8}{'F1':>7}{'PR AUC':>8}{'Caught':>9}{'False alarms':>14}")

    for key, name in MODELS.items():
        if key not in trained:
            continue
        model = trained[key]["model"]
        X = X_test if key in UNSCALED else X_test_scaled
        predicted = model.predict(X)
        precision, recall, _ = precision_recall_curve(y_test, model.predict_proba(X)[:, 1])
        _, false_alarms, missed, caught = confusion_matrix(y_test, predicted).ravel()
        print(f"{name:30}{precision_score(y_test, predicted):10.3f}{recall_score(y_test, predicted):8.3f}"
              f"{f1_score(y_test, predicted):7.3f}{auc(recall, precision):8.3f}"
              f"{f'{caught}/{caught + missed}':>9}{false_alarms:14}")


if __name__ == "__main__":
    main()

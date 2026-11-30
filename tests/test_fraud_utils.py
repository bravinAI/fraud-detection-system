import numpy as np
import pandas as pd
from src.fraud_utils import chronological_split, choose_fbeta_threshold, evaluate_probabilities, prepare_paysim_features


def test_chronological_split_is_ordered_and_disjoint():
    df = pd.DataFrame({"time": [5, 1, 4, 2, 3], "x": range(5)})
    train, val, test = chronological_split(df, "time", 0.6, 0.2)
    assert train.time.tolist() == [1, 2, 3]
    assert val.time.tolist() == [4]
    assert test.time.tolist() == [5]


def test_threshold_and_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    threshold, score = choose_fbeta_threshold(y, p)
    metrics = evaluate_probabilities(y, p, threshold)
    assert 0 <= threshold <= 1
    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == 0


def test_paysim_feature_engineering_excludes_ids_and_flag():
    df = pd.DataFrame({"step":[1,2],"type":["PAYMENT","TRANSFER"],"amount":[10.,20.],
      "oldbalanceOrg":[100.,100.],"newbalanceOrig":[90.,80.],"oldbalanceDest":[0.,0.],
      "newbalanceDest":[10.,20.],"isFraud":[0,1],"nameOrig":["a","b"],
      "nameDest":["c","d"],"isFlaggedFraud":[0,1]})
    X, y = prepare_paysim_features(df)
    assert "nameOrig" not in X.columns and "isFlaggedFraud" not in X.columns
    assert y.tolist() == [0,1]

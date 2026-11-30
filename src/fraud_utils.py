"""Reusable utilities for rare-event fraud detection."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             precision_score, recall_score, f1_score, fbeta_score,
                             confusion_matrix)


def chronological_split(df: pd.DataFrame, time_col: str, train_fraction: float = 0.70,
                        validation_fraction: float = 0.15):
    """Split by sorted row order after sorting on a time column; returns train/val/test copies."""
    if time_col not in df.columns:
        raise ValueError(f"Missing time column: {time_col}")
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1 and
            train_fraction + validation_fraction < 1):
        raise ValueError("Split fractions must be positive and sum to less than one")
    ordered = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    a = int(n * train_fraction)
    b = int(n * (train_fraction + validation_fraction))
    return ordered.iloc[:a].copy(), ordered.iloc[a:b].copy(), ordered.iloc[b:].copy()


def choose_fbeta_threshold(y_true, probabilities, beta: float = 2.0):
    """Choose a threshold on validation data only; return threshold and validation F-beta."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5, float(fbeta_score(y_true, probabilities >= 0.5, beta=beta, zero_division=0))
    p, r = precision[:-1], recall[:-1]
    denom = beta * beta * p + r
    scores = np.divide((1 + beta * beta) * p * r, denom,
                       out=np.zeros_like(p), where=denom != 0)
    idx = int(np.nanargmax(scores))
    return float(thresholds[idx]), float(scores[idx])


def evaluate_probabilities(y_true, probabilities, threshold: float):
    """Compute fraud-appropriate metrics at a supplied, previously selected threshold."""
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "average_precision_pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) == 2 else None,
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "f2": float(fbeta_score(y_true, predictions, beta=2, zero_division=0)),
        "true_positives": int(tp), "false_positives": int(fp),
        "true_negatives": int(tn), "false_negatives": int(fn),
        "fraud_cases": int(y_true.sum()), "transactions": int(len(y_true)),
        "false_alerts_per_10000": float(fp / max(len(y_true), 1) * 10000),
    }


def prepare_paysim_features(df: pd.DataFrame):
    """Build leakage-aware PaySim features; deliberately omit IDs and isFlaggedFraud."""
    required = {"step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
                "oldbalanceDest", "newbalanceDest", "isFraud"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"PaySim file is missing required columns: {sorted(missing)}")
    out = pd.DataFrame(index=df.index)
    out["step"] = pd.to_numeric(df["step"], errors="coerce")
    out["log_amount"] = np.log1p(pd.to_numeric(df["amount"], errors="coerce").clip(lower=0))
    out["oldbalanceOrg"] = pd.to_numeric(df["oldbalanceOrg"], errors="coerce")
    out["newbalanceOrig"] = pd.to_numeric(df["newbalanceOrig"], errors="coerce")
    out["oldbalanceDest"] = pd.to_numeric(df["oldbalanceDest"], errors="coerce")
    out["newbalanceDest"] = pd.to_numeric(df["newbalanceDest"], errors="coerce")
    out["origin_balance_error"] = (out["oldbalanceOrg"] - pd.to_numeric(df["amount"], errors="coerce") - out["newbalanceOrig"])
    out["destination_balance_error"] = (out["oldbalanceDest"] + pd.to_numeric(df["amount"], errors="coerce") - out["newbalanceDest"])
    type_dummies = pd.get_dummies(df["type"].astype("category"), prefix="type", dtype=int)
    out = pd.concat([out, type_dummies], axis=1)
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0)
    y = pd.to_numeric(df["isFraud"], errors="raise").astype(int)
    return out, y

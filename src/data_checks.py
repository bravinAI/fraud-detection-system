"""Dataset validation helpers."""
from pathlib import Path
import pandas as pd


def load_credit_card(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Place creditcard.csv at {path}")
    df = pd.read_csv(path)
    required = {"Time", "Amount", "Class"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Credit-card file is missing columns: {sorted(missing)}")
    if not set(df["Class"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Class must contain only 0 and 1")
    return df


def load_paysim(path, chunksize=None):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Place the PaySim CSV at {path}")
    usecols = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
               "oldbalanceDest", "newbalanceDest", "isFraud"]
    dtypes = {"step": "int32", "type": "category", "amount": "float64",
              "oldbalanceOrg": "float64", "newbalanceOrig": "float64",
              "oldbalanceDest": "float64", "newbalanceDest": "float64", "isFraud": "int8"}
    return pd.read_csv(path, usecols=usecols, dtype=dtypes)

import hashlib
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/Telco-Customer-Churn.csv")
SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"


def load_telco() -> tuple[pd.DataFrame, pd.Series]:
    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()

    if digest != SHA256:
        raise ValueError(f"Checksum mismatch for {DATA_PATH}: {digest}")

    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    y = (df.pop("Churn") == "Yes").astype(int)

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype("category")

    return df, y

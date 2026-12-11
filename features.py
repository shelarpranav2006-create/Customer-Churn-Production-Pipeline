"""Feature engineering shared by training (train.py) and the API (app.py)."""

import pandas as pd

SERVICES = [
    "PhoneService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


def add_features(df):
    """Create 3 new features from the raw customer columns."""
    df = df.copy()
    df["TenureGroup"] = pd.cut(
        df["tenure"], bins=[-1, 12, 24, 48, 100], labels=["0-1yr", "1-2yr", "2-4yr", "4yr+"]
    ).astype(str)
    df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    df["NumServices"] = (df[SERVICES] == "Yes").sum(axis=1)
    return df

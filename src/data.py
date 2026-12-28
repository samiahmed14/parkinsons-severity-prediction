"""Data contract and leakage-safe split."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
SEED = 1234567890
TARGET = "total_UPDRS"
GROUP = "subject#"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "parkinsons_updrs.data"
DEMO = ["age", "sex", "test_time"]
NONLINEAR = ["NHR", "HNR", "RPDE", "DFA", "PPE"]
VOICE = ["Jitter(%)", "Shimmer", *NONLINEAR]
FEATURES = DEMO + ["Jitter(%)","Jitter(Abs)","Jitter:RAP","Jitter:PPQ5","Jitter:DDP","Shimmer","Shimmer(dB)","Shimmer:APQ3","Shimmer:APQ5","Shimmer:APQ11","Shimmer:DDA"] + NONLINEAR
SUBSETS = {
    "All": FEATURES,
    "No Redundancy": [x for x in FEATURES if x not in ["Jitter:DDP","Shimmer:DDA"]],
    "Reduced": DEMO + VOICE,
    "Alternative Voice": DEMO + ["Jitter:PPQ5","Shimmer:APQ11"] + NONLINEAR,
    "Voice Only": VOICE,
    "Demographics Only": DEMO,
    "Demographics + Nonlinear Voice": DEMO + NONLINEAR,
}
def load_data(path=DATA):
    d = pd.read_csv(path)
    required = [GROUP,TARGET,*FEATURES]
    if not set(required).issubset(d.columns):
        raise ValueError(f"Missing columns: {sorted(set(required)-set(d.columns))}")
    if not np.isfinite(d[required].to_numpy(dtype=float)).all():
        raise ValueError("Null, infinite or non-numeric data")
    return d

def patient_split(d):
    ids = np.sort(d[GROUP].unique())
    i,j = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(ids, groups=ids))
    train = d[d[GROUP].isin(ids[i])].copy()
    test = d[d[GROUP].isin(ids[j])].copy()
    assert not set(train[GROUP]) & set(test[GROUP])
    return train, test

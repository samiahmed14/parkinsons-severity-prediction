"""Regression metrics and clustered uncertainty."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
def metrics(y,p):
    return {"rmse":float(np.sqrt(mean_squared_error(y,p))),"mae":float(mean_absolute_error(y,p)),"r2":float(r2_score(y,p))}
def patient_metrics(y,p,groups):
    d=pd.DataFrame({"patient":np.asarray(groups),"actual":np.asarray(y),"prediction":np.asarray(p)})
    d["sq"]=(d.actual-d.prediction)**2
    d["abs"]=abs(d.actual-d.prediction)
    a=d.groupby("patient").agg(recordings=("sq","size"),mse=("sq","mean"),mae=("abs","mean"))
    a["rmse"]=np.sqrt(a.mse)
    return a.reset_index()
def cluster_bootstrap_rmse(y,p,groups,n=2000,seed=42):
    """Resample full patients, not individual recordings; descriptive percentile CI."""
    a=patient_metrics(y,p,groups)
    rng=np.random.default_rng(seed)
    i=rng.integers(0,len(a),(n,len(a)))
    counts=a.recordings.to_numpy()[i]
    errors=(a.mse*a.recordings).to_numpy()[i]
    values=np.sqrt(errors.sum(axis=1)/counts.sum(axis=1))
    return np.quantile(values,[.025,.975]).tolist()

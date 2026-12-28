"""Local research demonstration API. Never use untrusted model artifacts."""
from functools import lru_cache
from math import isfinite
import joblib
import pandas as pd
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from .data import ROOT
app=FastAPI(title="UPDRS regression research demo",version="1.0",description="Academic demonstration only; not medical advice or a clinical tool.")
class Request(BaseModel):
    features:dict[str,float]
@lru_cache(maxsize=1)
def artifact():
    p=ROOT/"models"/"research_model.joblib"
    if not p.exists():
        raise HTTPException(503,"Run python -m src.train first.")
    return joblib.load(p)
@app.get("/health")
def health():
    return {"status":"ok","model_available":(ROOT/"models"/"research_model.joblib").exists()}
@app.get("/schema")
def schema():
    a=artifact()
    return {"model":a["name"],"features":a["features"],"purpose":"research only"}
@app.post("/predict")
def predict(request:Request):
    a=artifact();cols=a["features"]
    if set(request.features)!=set(cols) or not all(isfinite(x) for x in request.features.values()):
        raise HTTPException(422,f"Provide exactly these finite numerical features: {cols}")
    row=pd.DataFrame([request.features],columns=cols)
    score=float(a["model"].predict(row)[0])
    return {"predicted_total_UPDRS":score,"model":a["name"],"warning":"Research demonstration only; not validated for clinical use."}

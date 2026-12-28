"""Reproduce original configurations (default), or search all subsets with --full."""
import argparse,json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupKFold, GridSearchCV,cross_val_score
from .data import ROOT,DATA,TARGET,GROUP,SUBSETS,FEATURES,load_data,patient_split
from .models import model_specs,REFERENCE
from .evaluate import metrics,patient_metrics,cluster_bootstrap_rmse

def run(data_path=DATA,out=ROOT/"results"/"reproduced",model_path=ROOT/"models"/"research_model.joblib",full=False,skip_xgb=False):
    d=load_data(data_path); train,test=patient_split(d)
    g=train[GROUP]; cv=GroupKFold(5)
    for i,j in cv.split(train,train[TARGET],g):
        assert not set(g.iloc[i]) & set(g.iloc[j])
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    rows=[]; selected={}
    def evaluate(name,sub,cols,model,cv_rmse,cv_sd):
        model.fit(train[cols],train[TARGET])
        p=model.predict(test[cols])
        fit=metrics(train[TARGET],model.predict(train[cols]))
        r=metrics(test[TARGET],p)
        ci=cluster_bootstrap_rmse(test[TARGET],p,test[GROUP])
        rows.append({"model":name,"subset":sub,"cv_rmse":cv_rmse,"cv_sd":cv_sd,"train_rmse":fit["rmse"],"validation_rmse":r["rmse"],"validation_mae":r["mae"],"validation_r2":r["r2"],"rmse_ci_low":ci[0],"rmse_ci_high":ci[1]})
        selected[name]=(model,cols,p)
    evaluate("Mean baseline","All",FEATURES,DummyRegressor(strategy="mean"),np.nan,np.nan)
    for name,(est,grid) in model_specs(not skip_xgb).items():
        if full:
            candidates=[]
            for sub,cols in SUBSETS.items():
                s=GridSearchCV(clone(est),grid,cv=cv,scoring="neg_root_mean_squared_error",n_jobs=1,refit=False,error_score="raise")
                s.fit(train[cols],train[TARGET],groups=g)
                i=s.best_index_
                candidates.append((-s.best_score_,sub,s.best_params_,s.cv_results_["std_test_score"][i]))
            score,sub,params,sd=min(candidates,key=lambda x:x[0])
        else:
            sub,params=REFERENCE[name]
            scores=-cross_val_score(clone(est).set_params(**params),train[SUBSETS[sub]],train[TARGET],groups=g,cv=cv,scoring="neg_root_mean_squared_error",error_score="raise")
            score,sd=scores.mean(),scores.std()
        evaluate(name,sub,SUBSETS[sub],clone(est).set_params(**params),score,sd)
        print(f"{name}: CV RMSE {score:.3f}, validation RMSE {rows[-1]['validation_rmse']:.3f}",flush=True)
    table=pd.DataFrame(rows)
    table.to_csv(out/"model_comparison.csv",index=False)
    winner=table.dropna(subset=["cv_rmse"]).sort_values("cv_rmse").iloc[0]
    name=winner.model; fitted,cols,p=selected[name]
    model_path=Path(model_path); model_path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":fitted,"features":cols,"name":name,"purpose":"research only"},model_path)
    patient_metrics(test[TARGET],p,test[GROUP]).to_csv(out/"patient_metrics.csv",index=False)
    pd.DataFrame({"patient":test[GROUP],"actual":test[TARGET],"predicted":p}).to_csv(out/"predictions.csv",index=False)
    (out/"run_metadata.json").write_text(json.dumps({"selected_by":"training CV RMSE","selected_model":name,"train_rows":len(train),"validation_rows":len(test),"train_patients":int(train[GROUP].nunique()),"validation_patients":int(test[GROUP].nunique()),"full_grid_search":full,"xgboost_skipped":skip_xgb,"bootstrap":"2000 patient-level percentile resamples; conditional on fitted model and nine held-out patients"},indent=2))
    return table

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA); p.add_argument("--out",type=Path,default=ROOT/"results"/"reproduced")
    p.add_argument("--model",type=Path,default=ROOT/"models"/"research_model.joblib")
    p.add_argument("--full",action="store_true"); p.add_argument("--skip-xgb",action="store_true")
    a=p.parse_args(); run(a.data,a.out,a.model,a.full,a.skip_xgb)

"""Model families and original search spaces."""
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor,RandomForestRegressor
from .data import SEED
def model_specs(include_xgb=True):
    models={
        "OLS":(LinearRegression(),{}),
        "Ridge":(make_pipeline(StandardScaler(), Ridge()),{"ridge__alpha":[.1,1,10,100,1000,10000]}),
        "SVR":(make_pipeline(StandardScaler(), SVR()),[{"svr__kernel":["linear"],"svr__C":[.1,1,10],"svr__epsilon":[.1,1]},{"svr__kernel":["rbf"],"svr__C":[.1,1,10],"svr__gamma":[.001,.01,.1],"svr__epsilon":[.1,1]}]),
        "Bagging":(BaggingRegressor(estimator=DecisionTreeRegressor(random_state=SEED),random_state=SEED,n_jobs=1),{"n_estimators":[100,200],"estimator__min_samples_leaf":[1,5]}),
        "Random Forest":(RandomForestRegressor(random_state=SEED,n_jobs=1),{"n_estimators":[200],"max_features":[.33,.67,1.0],"min_samples_leaf":[5,10,20],"max_depth":[3,5,10]})
    }
    if include_xgb:
        from xgboost import XGBRegressor
        models["XGBoost"]=(XGBRegressor(objective="reg:squarederror",tree_method="hist",random_state=SEED,n_jobs=1),{"n_estimators":[100,200],"learning_rate":[.01,.03,.1],"max_depth":[1,2],"reg_lambda":[1,10,100]})
    return models

# Configurations selected by the original study's training-only CV.
REFERENCE={
    "OLS":("Demographics + Nonlinear Voice",{}),
    "Ridge":("Demographics + Nonlinear Voice",{"ridge__alpha":1000}),
    "SVR":("Demographics + Nonlinear Voice",{"svr__C":1,"svr__epsilon":1,"svr__gamma":.001,"svr__kernel":"rbf"}),
    "Bagging":("Voice Only",{"estimator__min_samples_leaf":5,"n_estimators":200}),
    "Random Forest":("Demographics Only",{"max_depth":3,"max_features":.33,"min_samples_leaf":20,"n_estimators":200}),
    "XGBoost":("Voice Only",{"learning_rate":.03,"max_depth":1,"n_estimators":200,"reg_lambda":100}),
}

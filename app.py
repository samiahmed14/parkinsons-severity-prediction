"""Streamlit results explorer; no clinical predictions."""
from pathlib import Path
import pandas as pd
import streamlit as st
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="Parkinson’s | ML benchmark",layout="wide")
st.title("Parkinson’s severity prediction")
st.caption("Research benchmark • patient-grouped regression")
st.warning("Academic research only. These models are not clinically validated.")
a,b,c,d=st.columns(4)
for col,label,value in [(a,"Recordings","5,875"),(b,"Patients","42"),(c,"Held-out patients","9"),(d,"Model families","6")]:
    col.metric(label,value)
source=st.radio("Results",["Original study","Reproduced run"],horizontal=True)
path=ROOT/"results"/("original_model_comparison.csv" if source=="Original study" else "reproduced/model_comparison.csv")
if not path.exists():
    st.info("Run python -m src.train to create reproduced results.");st.stop()
df=pd.read_csv(path)
metric=st.selectbox("Metric",["validation_rmse","cv_rmse","validation_mae","validation_r2"])
view=df[["model",metric]].dropna().sort_values(metric,ascending=metric!="validation_r2")
st.bar_chart(view.set_index("model"))
st.dataframe(df,hide_index=True,use_container_width=True)
st.download_button("Download displayed results",df.to_csv(index=False),"model_comparison.csv")
st.subheader("Generalization across patients")
patient_path=ROOT/"results"/("original_patient_metrics.csv" if source=="Original study" else "reproduced/patient_metrics.csv")
if patient_path.exists():
    p=pd.read_csv(patient_path);st.bar_chart(p.assign(patient=p.patient.astype(str)).set_index("patient")["rmse"])
st.markdown("**Interpretation:** Ridge led grouped cross-validation, but the demographic-only Random Forest marginally beat the mean-only baseline on held-out patients. The small cohort limits generalization.")

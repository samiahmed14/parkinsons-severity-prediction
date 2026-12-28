"""Generate portfolio graphics from the original recorded metrics."""
from .data import ROOT,load_data,patient_split,TARGET
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.labelcolor":"#243449","text.color":"#243449","xtick.color":"#46566b","ytick.color":"#46566b","figure.dpi":150})
def main():
    out=ROOT/"results"/"figures";out.mkdir(exist_ok=True)
    d=pd.read_csv(ROOT/"results"/"original_model_comparison.csv")
    m=d.dropna(subset=["cv_rmse"]).sort_values("cv_rmse")
    fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,key,title in zip(axs,["cv_rmse","validation_rmse"],["Grouped training CV","Held-out patients"]):
        v=m[key]
        ax.barh(m.model,v,color=["#087e8b" if x=="Ridge" else "#9bb5ca" for x in m.model])
        for i,x in enumerate(v):ax.text(x+.08,i,f"{x:.3f}",va="center",fontsize=9)
        ax.set_xlim(0,16.5);ax.set_xlabel("RMSE (UPDRS points)");ax.set_title(title,loc="left")
        ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
    axs[1].axvline(13.033,color="#d97706",ls="--",label="Mean baseline 13.033");axs[1].legend(loc="lower right",fontsize=9)
    axs[0].invert_yaxis()
    fig.suptitle("Cross-validation rankings do not transfer to new patients",fontsize=15,y=.99)
    fig.tight_layout();fig.savefig(out/"model_comparison.png",bbox_inches="tight");plt.close(fig)
    p=pd.read_csv(ROOT/"results"/"original_patient_metrics.csv").sort_values("rmse")
    fig,ax=plt.subplots(figsize=(8,4.5));ax.barh(p.patient.astype(str),p.rmse,color="#087e8b")
    for i,x in enumerate(p.rmse):ax.text(x+.2,i,f"{x:.2f}",va="center",fontsize=9)
    ax.set_xlim(0,29);ax.set_xlabel("RMSE (UPDRS points)");ax.set_ylabel("Held-out subject ID");ax.set_title("Ridge prediction error varies substantially by patient",loc="left")
    fig.tight_layout();fig.savefig(out/"patient_errors.png",bbox_inches="tight");plt.close(fig)
    train,_=patient_split(load_data())
    fig,ax=plt.subplots(figsize=(8,4));ax.hist(train[TARGET],bins=30,color="#087e8b",edgecolor="white")
    ax.set_title("Training target distribution",loc="left");ax.set_xlabel("Total UPDRS");ax.set_ylabel("Recordings")
    fig.tight_layout();fig.savefig(out/"target_distribution.png",bbox_inches="tight");plt.close(fig)
if __name__=="__main__":main()

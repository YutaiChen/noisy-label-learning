"""Independent evaluation and strict submission validation ."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent
CLASSES = list(range(6))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read_submission(path, template_path, value_col):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    with template_path.open(newline="", encoding="utf-8-sig") as f:
        template = list(csv.reader(f))
    expected_header = ["sample_id", value_col]
    require(rows[0] == template[0] == expected_header, f"{path.name}: incorrect headers")
    require(all(len(r) == 2 for r in rows[1:]), f"{path.name}: malformed rows")
    ids = [r[0] for r in rows[1:]]
    require(ids == [r[0] for r in template[1:]], f"{path.name}: sample ID/order mismatch")
    require(len(ids) == len(set(ids)) and all(ids), f"{path.name}: missing or duplicate IDs")
    raw = [r[1] for r in rows[1:]]
    if value_col == "predicted_label":
        require(all(re.fullmatch(r"[0-5]", v) for v in raw), "Predicted labels must be integer 0–5")
        values = np.array(raw, dtype=int)
    else:
        values = np.array(raw, dtype=float)
        require(np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(), "Noise scores must be finite and in [0,1]")
        require(len(np.unique(values)) > 2, "Noise scores must be continuous, not binary")
    return ids, values

def summarize(y, pred):
    return dict(Accuracy=accuracy_score(y,pred),
                Macro_Precision=precision_score(y,pred,labels=CLASSES,average="macro",zero_division=0),
                Macro_Recall=recall_score(y,pred,labels=CLASSES,average="macro",zero_division=0),
                Macro_F1=f1_score(y,pred,labels=CLASSES,average="macro",zero_division=0))

def run(data_dir, noise_path, prediction_path, dev_path, out):
    out.mkdir(parents=True,exist_ok=True)
    ids, noise = read_submission(noise_path, data_dir/"noise_score_template.csv", "noise_probability")
    test_ids, test_pred = read_submission(prediction_path,data_dir/"prediction_template.csv","predicted_label")
    train = pd.read_csv(data_dir/"train_noisy.csv")
    dev = pd.read_csv(data_dir/"dev_clean.csv")
    test = pd.read_csv(data_dir/"test.csv")
    require(set(ids)==set(train.sample_id) and len(ids)==len(train), "Train coverage mismatch")
    require(set(test_ids)==set(test.sample_id) and len(test_ids)==len(test), "Test coverage mismatch")
    sets = [set(df.group_id) for df in (train,dev,test)]
    require(not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]), "Group overlap")
    features = [f"x{i:03d}" for i in range(160)]
    for df in (train,dev,test):
        require(df.sample_id.is_unique and not df.isna().any().any(), "Invalid raw data")
        require(np.isfinite(df[features].to_numpy()).all(), "Nonfinite features")
    audit = {"noise_rows":len(ids),"test_rows":len(test_ids),"noise_min":float(noise.min()),"noise_max":float(noise.max()),
        "noise_mean":float(noise.mean()),"noise_unique":int(len(np.unique(noise))),
        "test_counts":{str(c):int((test_pred==c).sum()) for c in CLASSES},
        "sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (noise_path,prediction_path)},
        "headers_exact":True,"sample_id_order_exact":True,"unique_and_complete_ids":True,"values_valid":True,"groups_disjoint":True}
    pred = pd.read_csv(dev_path)
    require(pred.sample_id.is_unique and set(pred.sample_id)==set(dev.sample_id) and len(pred)==len(dev),"Dev coverage mismatch")
    merged = dev[["sample_id","group_id","label"]].merge(pred[["sample_id","predicted_label"]],on="sample_id",validate="one_to_one")
    require(merged.predicted_label.isin(CLASSES).all(),"Invalid dev prediction")
    y = merged.label.to_numpy(); p = merged.predicted_label.to_numpy()
    metrics = summarize(y,p)
    pd.DataFrame([metrics]).to_csv(out/"final_metrics.csv",index=False)
    group = pd.DataFrame([{"Group":g,"Samples":len(d),**summarize(d.label,d.predicted_label)} for g,d in merged.groupby("group_id")])
    group.to_csv(out/"group_metrics.csv",index=False)
    report = pd.DataFrame(classification_report(y,p,labels=CLASSES,output_dict=True,zero_division=0)).T
    report.to_csv(out/"class_metrics.csv")
    cm = confusion_matrix(y,p,labels=CLASSES)
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(out/"confusion_matrix.csv")
    fig,ax=plt.subplots(figsize=(6.0,4.8))
    sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",cbar=False,xticklabels=CLASSES,yticklabels=CLASSES,ax=ax)
    ax.set(xlabel="Predicted class",ylabel="True class",title="Clean development set – confusion matrix")
    fig.tight_layout(); fig.savefig(out/"confusion_matrix.png",dpi=220); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3.2))
    ax.hist(noise,bins=np.linspace(0,1,21),color="#4878a8",edgecolor="white"); ax.set(xlabel="Estimated error probability",ylabel="Training samples",title="Distribution of Task 1 scores")
    fig.tight_layout(); fig.savefig(out/"noise_distribution.png",dpi=220); plt.close(fig)
    audit.update({"dev_metrics":metrics,"worst_group_macro_f1":float(group.Macro_F1.min()),"group_gap":float(group.Macro_F1.max()-group.Macro_F1.min())})
    (out/"submission_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(json.dumps(audit,indent=2))
    return audit

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=ROOT/"data")
    parser.add_argument("--noise",type=Path,default=ROOT/"outputs/task1/train_noise_scores.csv")
    parser.add_argument("--predictions",type=Path,default=ROOT/"outputs/task2_final/test_predictions.csv")
    parser.add_argument("--dev",type=Path,default=ROOT/"outputs/task2_final/dev_predictions.csv")
    parser.add_argument("--output-dir",type=Path,default=ROOT/"outputs/evaluation")
    args=parser.parse_args()
    run(args.data_dir,args.noise,args.predictions,args.dev,args.output_dir)

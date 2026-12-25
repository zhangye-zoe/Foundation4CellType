"""Clustering and supervised linear probing with explicit cell-ID alignment."""
import json
from pathlib import Path
import h5py
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, average_precision_score
from sklearn.preprocessing import label_binarize

def load_features(paths):
    xs,ids,slides=[],[],[]
    signature=None
    for p in paths:
        with h5py.File(p,"r") as f:
            sig=(str(f.attrs["encoder"]),float(f.attrs["fov_um"]),f["features"].shape[1])
            if signature is not None and signature!=sig:
                raise ValueError("Inconsistent embedding model, FOV or dimension")
            signature=sig
            xs.append(f["features"][:])
            cell_ids=f["cell_id"].asstr()[:]
            ids.extend(cell_ids)
            slides.extend([str(f.attrs["slide_id"])]*len(cell_ids))
    if len(set(ids))!=len(ids):
        raise ValueError("Duplicate cell IDs across feature files")
    x=np.concatenate(xs)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite embedding")
    return x,pd.DataFrame({"cell_id":ids,"slide_id":slides}),signature

def output(df,path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if p.suffix==".parquet":
        df.to_parquet(p,index=False)
    else:
        df.to_csv(p,index=False)

def cluster(a):
    x,df,_=load_features(a.features)
    if not 2<=a.k<=len(df):
        raise ValueError("Invalid cluster count")
    x=StandardScaler().fit_transform(x)
    km=MiniBatchKMeans(n_clusters=a.k,batch_size=4096,n_init=3,random_state=a.seed)
    df["cluster_id"]=km.fit_predict(x)
    # Cluster IDs are not biological identities.
    output(df,a.out)

def train(a):
    x,df,sig=load_features(a.features)
    labels=pd.read_csv(a.labels,dtype={"cell_id":str,"label":str,"split":str,"patient_id":str})
    required={"cell_id","label","split","patient_id"}
    if not required.issubset(labels.columns) or labels.cell_id.duplicated().any():
        raise ValueError("Labels need unique cell_id,label,split,patient_id")
    df=df.merge(labels[list(required)],on="cell_id",how="left",validate="one_to_one",sort=False)
    known=df.label.notna()
    if df.loc[known,["patient_id","split"]].isna().any().any():
        raise ValueError("Every labeled cell needs split and patient_id")
    if not set(df.loc[known,"split"]).issubset({"train","val","test"}):
        raise ValueError("Use train/val/test splits")
    if (df.loc[known].groupby("patient_id").split.nunique()>1).any() or (df.loc[known].groupby("slide_id").split.nunique()>1).any():
        raise ValueError("Patient or slide leakage across splits")
    tr=(known & df.split.eq("train")).to_numpy()
    te=(known & df.split.eq("test")).to_numpy()
    if not tr.any() or not te.any():
        raise ValueError("Need independent train and test labels")
    y=df.label.to_numpy()
    scaler=StandardScaler().fit(x[tr])
    clf=SGDClassifier(loss="log_loss",class_weight="balanced",alpha=a.alpha,
                      random_state=a.seed,max_iter=1000,tol=1e-4)
    clf.fit(scaler.transform(x[tr]),y[tr])
    if not set(y[te]).issubset(set(clf.classes_)):
        raise ValueError("Test includes classes absent from training")
    prob=clf.predict_proba(scaler.transform(x[te]))
    pred=clf.classes_[prob.argmax(1)]
    # Macro metrics over classes represented in the test reference set.
    active=np.array([c in set(y[te]) for c in clf.classes_])
    onehot=(y[te,None]==clf.classes_[None,:]).astype(int)
    metrics={"ACC":accuracy_score(y[te],pred),
             "mF1":f1_score(y[te],pred,labels=clf.classes_[active],average="macro",zero_division=0),
             "BACC":balanced_accuracy_score(y[te],pred),
             "mAP":average_precision_score(onehot[:,active],prob[:,active],average="macro"),
             "n_train":int(tr.sum()),"n_test":int(te.sum()),"test_classes":clf.classes_[active].tolist()}
    dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
    joblib.dump({"scaler":scaler,"classifier":clf,"signature":sig},dest/"linear.joblib")
    (dest/"metrics.json").write_text(json.dumps(metrics,indent=2))
    result=df.loc[te,["cell_id","slide_id","label","patient_id"]].copy()
    result["prediction"]=pred
    for j,c in enumerate(clf.classes_):
        result["prob:"+str(c)]=prob[:,j]
    output(result,dest/"test_predictions.parquet")
    print(metrics)

def predict(a):
    x,df,sig=load_features(a.features)
    model=joblib.load(a.model)
    if model["signature"]!=sig:
        raise ValueError("Embedding signature differs from trained classifier")
    clf=model["classifier"]
    p=clf.predict_proba(model["scaler"].transform(x))
    df["prediction"]=clf.classes_[p.argmax(1)]
    for j,c in enumerate(clf.classes_):
        df["prob:"+str(c)]=p[:,j]
    output(df,a.out)

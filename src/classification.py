import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import confusion_matrix

# =====================================
# PATHS
# =====================================

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"

df = pd.read_csv(RESULTS / "features.csv")

print("Loaded dataset:", df.shape)

# =====================================
# LABEL + FEATURES
# =====================================

y = df["label"].values
feature_cols = [c for c in df.columns if c not in ["subject","label"]]

# =====================================
# BLOCK SELECTOR (IMPORTANT)
# =====================================

def select_blocks(blocks):
    return [c for c in feature_cols if any(c.split("_")[0]==b for b in blocks)]

# =====================================
# BLOCK COMBINATIONS
# =====================================

BLOCK_SETS = {
    "B1":["B1"],
    "B2":["B2"],
    "B3":["B3"],
    "B1_2":["B1","B2"],
    "B2_3":["B2","B3"],
    "B1_2_3":["B1","B2","B3"]
}

# =====================================
# METRICS
# =====================================

def metrics(y_true,y_pred):
    tn,fp,fn,tp = confusion_matrix(y_true,y_pred).ravel()
    acc = (tp+tn)/(tp+tn+fp+fn)
    sens = tp/(tp+fn+1e-9)
    spec = tn/(tn+fp+1e-9)
    return acc,sens,spec

# =====================================
# MAIN LOOP
# =====================================

RESULTS_DICT={}
METRIC_TABLE=[]

for name,blocks in BLOCK_SETS.items():

    print("\n================",name,"================")

    cols = select_blocks(blocks)

    if len(cols)==0:
        print("No features for",name)
        continue

    X = df[cols].values

    rf_importances=[]
    xgb_importances=[]
    scores=[]

    for i in range(200):   # keep 200 (1000 later if needed)

        Xtr,Xte,Ytr,Yte = train_test_split(
            X,y,test_size=0.1,stratify=y,random_state=i
        )

        scaler = StandardScaler()
        Xtr = scaler.fit_transform(Xtr)
        Xte = scaler.transform(Xte)

        rf = RandomForestClassifier(n_estimators=300,random_state=i)
        xgb = XGBClassifier(eval_metric="logloss",random_state=i)

        rf.fit(Xtr,Ytr)
        xgb.fit(Xtr,Ytr)

        pred = rf.predict(Xte)

        acc,sens,spec = metrics(Yte,pred)
        scores.append([acc,sens,spec])

        rf_importances.append(rf.feature_importances_)
        xgb_importances.append(xgb.feature_importances_)

    scores=np.array(scores)

    ACC=scores[:,0].mean()
    SEN=scores[:,1].mean()
    SPE=scores[:,2].mean()

    METRIC_TABLE.append([name,ACC,SEN,SPE])

    rf_imp=np.mean(rf_importances,axis=0)
    xgb_imp=np.mean(xgb_importances,axis=0)

    rf_top=np.argsort(rf_imp)[-10:][::-1]
    xgb_top=np.argsort(xgb_imp)[-10:][::-1]

    rf_feats=[cols[i] for i in rf_top]
    xgb_feats=[cols[i] for i in xgb_top]

    common=list(set(rf_feats).intersection(xgb_feats))

    RESULTS_DICT[name]={
        "rf_top10":rf_feats,
        "xgb_top10":xgb_feats,
        "common_top5":common[:5]
    }

    print("Accuracy:",round(ACC,3))
    print("Sensitivity:",round(SEN,3))
    print("Specificity:",round(SPE,3))
    print("Common top5:",common[:5])

# =====================================
# SAVE OUTPUT
# =====================================

metric_df=pd.DataFrame(METRIC_TABLE,
        columns=["Block","Accuracy","Sensitivity","Specificity"])

metric_df.to_csv(RESULTS/"block_metrics.csv",index=False)

rows=[]
for k,v in RESULTS_DICT.items():
    for f in v["common_top5"]:
        rows.append([k,f])

pd.DataFrame(rows,columns=["Block","Feature"]).to_csv(
    RESULTS/"top_features.csv",index=False)

print("\nSaved:")
print("results/block_metrics.csv")
print("results/top_features.csv")
print("\nDONE STEP-3")

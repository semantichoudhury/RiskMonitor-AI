"""RiskMonitor AI: reproducible banking-risk portfolio demonstration.

Run from repository root: python monitoring_custom.py [--uci] [--mlflow]
No employer data or production deployment. All monitoring periods are simulated.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import uuid
import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, brier_score_loss, precision_score,
                             recall_score, f1_score)
from riskmonitor_store import persist
from riskmonitor_report import generate_report

CONFIG_PATH = Path(__file__).with_name("riskmonitor_config.json")
METRICS = ["label_count","status","auc","auc_ci_low","auc_ci_high","gini","brier",
           "precision","recall","f1","observed_default_rate","predicted_default_rate"]
ISSUE_COLS = ["issue_id","run_id","model","month","metric","value","severity",
              "owner","due_date","status","decision","notes"]

def load_config(path=CONFIG_PATH):
    c = json.loads(Path(path).read_text())
    if not (0 < c["psi_amber"] < c["psi_red"]):
        raise ValueError("PSI thresholds must be positive and ordered.")
    if not (0 < c["classification_threshold"] < 1):
        raise ValueError("Classification threshold must be between 0 and 1.")
    if not (1 <= c["stable_cycles"] < c["monitoring_cycles"]):
        raise ValueError("Need at least one stable and one changed cycle.")
    return c

def finite(x):
    arr = np.asarray(x, dtype=float)
    return arr[np.isfinite(arr)]

def reference_edges(reference, bins=10):
    a = finite(reference)
    if not len(a):
        return None
    cuts = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(cuts) == 1:
        v = float(cuts[0])
        return np.array([-np.inf, v, np.nextafter(v, np.inf), np.inf])
    return np.r_[-np.inf, cuts[1:-1], np.inf]

def distribution_psi(a, b, eps=1e-6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.sum() == 0 or b.sum() == 0:
        return np.nan
    a = np.maximum(a / a.sum(), eps)
    b = np.maximum(b / b.sum(), eps)
    a, b = a / a.sum(), b / b.sum()
    return float(np.sum((b - a) * np.log(b / a)))

def psi(reference, current, bins=10, edges=None):
    a, b = finite(reference), finite(current)
    if not len(a) or not len(b):
        return np.nan
    edges = reference_edges(a, bins) if edges is None else edges
    return distribution_psi(np.histogram(a, edges)[0],
                            np.histogram(b, edges)[0])

def categorical_psi(reference, current):
    a = pd.Series(reference).astype("string").fillna("<Missing>").value_counts()
    b = pd.Series(current).astype("string").fillna("<Missing>").value_counts()
    keys = a.index.union(b.index)
    return distribution_psi(a.reindex(keys, fill_value=0),
                            b.reindex(keys, fill_value=0))

def alert_status(value, amber=0.10, red=0.25):
    if not np.isfinite(value):
        return "Unavailable"
    return "Red" if value >= red else "Amber" if value >= amber else "Green"

def auc_interval(y, p, reps=100, seed=42):
    if reps <= 0 or len(np.unique(y)) < 2:
        return np.nan, np.nan
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) > 1:
            vals.append(roc_auc_score(y[i], p[i]))
    return tuple(np.quantile(vals, [.025,.975])) if vals else (np.nan, np.nan)

def performance(y, score, threshold=.5, reps=0, seed=42):
    frame = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(score, float)})
    frame = frame.dropna()
    frame = frame[frame.y.isin([0, 1]) & frame.p.between(0, 1)]
    out = {k: np.nan for k in METRICS}
    out.update(label_count=len(frame), status="Unavailable — no labels")
    if frame.empty:
        return out
    y, p = frame.y.to_numpy(), frame.p.to_numpy()
    pred = p >= threshold
    out.update(status="Available" if len(np.unique(y)) == 2 else "Single class — AUC unavailable",
               brier=brier_score_loss(y, p),
               precision=precision_score(y, pred, zero_division=0),
               recall=recall_score(y, pred, zero_division=0),
               f1=f1_score(y, pred, zero_division=0),
               observed_default_rate=float(y.mean()), predicted_default_rate=float(p.mean()))
    if len(np.unique(y)) == 2:
        auc = roc_auc_score(y,p)
        low, high = auc_interval(y,p,reps,seed)
        out.update(auc=auc, gini=2*auc-1, auc_ci_low=low, auc_ci_high=high)
    return out

def calibration_table(y, p):
    df = pd.DataFrame({"label": np.asarray(y,float), "score": np.asarray(p,float)}).dropna()
    df = df[df.label.isin([0,1]) & df.score.between(0,1)].copy()
    if df.empty:
        return []
    df["band"] = pd.cut(df.score, np.linspace(0,1,11), include_lowest=True)
    t = df.groupby("band", observed=True).agg(
        records=("label","size"), observed=("label","mean"), predicted=("score","mean"))
    return [dict(band=str(b), records=int(r.records), observed=r.observed,
                 predicted=r.predicted) for b,r in t.iterrows()]

def load_data(use_uci, config):
    if use_uci:
        from ucimlrepo import fetch_ucirepo
        data = fetch_ucirepo(id=350)
        mapping = {"X1":"credit_limit","X6":"repayment_status",
                   "X12":"bill_amount","X18":"payment_amount"}
        missing = set(mapping)-set(data.data.features.columns)
        if missing:
            raise ValueError(f"UCI column names changed or missing: {sorted(missing)}")
        df = data.data.features[list(mapping)].rename(columns=mapping).copy()
        df["label"] = data.data.targets.iloc[:,0].astype(int).to_numpy()
        return df.reset_index(drop=True)
    x,y = make_classification(n_samples=config["synthetic_records"], n_features=4,
                             n_informative=3, n_redundant=0,
                             random_state=config["seed"])
    df = pd.DataFrame(x, columns=[f"feature_{i}" for i in range(1,5)])
    df["label"] = y
    return df

def build_models(use_uci, seed):
    champion = make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                             LogisticRegression(max_iter=1000,random_state=seed))
    if use_uci:
        from xgboost import XGBClassifier
        challenger = make_pipeline(SimpleImputer(strategy="median"),
                     XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.05,
                                   random_state=seed,n_jobs=2,eval_metric="logloss"))
        name = "xgboost-v1"
    else:
        challenger = make_pipeline(SimpleImputer(strategy="median"),
                     HistGradientBoostingClassifier(random_state=seed,max_iter=100))
        name = "gradient-boosting-v1"
    return {"logistic-v1":champion,name:challenger}

def fingerprint(frame):
    return hashlib.sha256(pd.util.hash_pandas_object(frame,index=True).values.tobytes()).hexdigest()

def write_frame(root,name,rows,columns=None):
    df = pd.DataFrame(rows,columns=columns)
    df.to_csv(root / f"{name}.csv",index=False)
    return df

def run_monitoring(use_uci=False, config_path=CONFIG_PATH, output_base="artifacts/custom",
                   use_mlflow=False):
    c = load_config(config_path)
    seed = c["seed"]
    dataset = "uci" if use_uci else "synthetic"
    root = Path(output_base)/dataset
    root.mkdir(parents=True,exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8]
    run_dir = root/"runs"/run_id
    run_dir.mkdir(parents=True)
    raw = load_data(use_uci,c)
    features = [k for k in raw if k != "label"]
    train, rest = train_test_split(raw,test_size=.4,stratify=raw.label,random_state=seed)
    reference,pool = train_test_split(rest,test_size=.5,stratify=rest.label,random_state=seed)
    reference = reference.copy()
    cut = train[features[0]].median()
    reference["segment"] = np.where(reference[features[0]] < cut,"Segment A","Segment B")
    models = build_models(use_uci,seed)
    refs, bins_by_model, ref_metrics = {}, {}, {}
    drift,perf,cal,quality,registry,reviews,issues = [],[],[],[],[],[],[]
    threshold = c["classification_threshold"]
    def maybe_issue(model,month,metric,value,severity):
        if severity not in ("Red","Amber"):
            return
        issues.append(dict(issue_id=f"{run_id}:{model}:{month}:{metric}",run_id=run_id,
                           model=model,month=month,metric=metric,value=value,severity=severity,
                           owner="Unassigned",due_date="",status="Open",
                           decision="Not reviewed",notes=""))
    for name, model in models.items():
        model.fit(train[features],train.label)
        scores = model.predict_proba(reference[features])[:,1]
        refs[name] = scores
        ref_metrics[name] = performance(reference.label,scores,threshold)
        bins_by_model[name] = {f:reference_edges(reference[f],c["psi_bins"]) for f in features}
        bins_by_model[name]["score"] = reference_edges(scores,c["psi_bins"])
        model_path = run_dir/f"{name}.joblib"
        joblib.dump(model,model_path)
        pd.DataFrame({"row_id":reference.index,"score":scores,
                      "label":reference.label.to_numpy()}).to_csv(
                          run_dir/f"{name}_reference.csv",index=False)
        registry.append(dict(model=name,role="Champion" if name=="logistic-v1" else "Challenger",
                             dataset=dataset,version=run_id,training_records=len(train),
                             reference_records=len(reference),monitoring_pool=len(pool),
                             reference_auc=ref_metrics[name]["auc"],
                             reference_brier=ref_metrics[name]["brier"],
                             training_fingerprint=fingerprint(train),
                             reference_fingerprint=fingerprint(reference),
                             model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest()))
    # Persist finite interior boundaries; outer edges are -inf and +inf.
    (run_dir/"reference_bins.json").write_text(json.dumps(
        {m:{f:e[1:-1].tolist() for f,e in es.items()} for m,es in bins_by_model.items()},indent=2))
    (run_dir/"config_used.json").write_text(json.dumps(c,indent=2))
    scale = reference[features[0]].std()
    if not np.isfinite(scale) or scale == 0:
        scale = 1.
    z = ((pool[features[0]]-reference[features[0]].mean())/scale).fillna(0)
    for month in range(1,c["monitoring_cycles"]+1):
        shift = c["drift_step"] * max(0, month-c["stable_cycles"])
        batch = pool.sample(n=min(c["monthly_records"],len(pool)),
                            weights=np.exp(np.clip(shift*z,-5,5)),
                            random_state=seed+100+month).copy()
        batch["segment"] = np.where(batch[features[0]] < cut,"Segment A","Segment B")
        if month >= c["labels_delayed_from"]:
            batch["label"] = np.nan
        quality.append(dict(month=month,records=len(batch),schema_ok=all(f in batch for f in features),
                            missing_features=int(batch[features].isna().sum().sum()),
                            duplicate_ids=int(batch.index.duplicated().sum()),
                            labels_available=int(batch.label.notna().sum()),
                            labels_missing=int(batch.label.isna().sum())))
        for name,model in models.items():
            scores = model.predict_proba(batch[features])[:,1]
            current = batch.assign(score=scores)
            for f in features+["score","segment"]:
                a = refs[name] if f=="score" else reference[f]
                b = current[f]
                if f=="segment":
                    value = categorical_psi(a,b)
                    ks_stat=ks_p=np.nan
                    n_ref,n_cur=len(a),len(b)
                else:
                    fa,fb=finite(a),finite(b)
                    value=psi(fa,fb,edges=bins_by_model[name][f])
                    ks=ks_2samp(fa,fb) if len(fa) and len(fb) else None
                    ks_stat=ks.statistic if ks else np.nan
                    ks_p=ks.pvalue if ks else np.nan
                    n_ref,n_cur=len(fa),len(fb)
                flag=alert_status(value,c["psi_amber"],c["psi_red"])
                drift.append(dict(model=name,month=month,feature=f,psi=value,
                                  ks=ks_stat,ks_pvalue=ks_p,n_reference=n_ref,
                                  n_current=n_cur,alert=flag))
                maybe_issue(name,month,"PSI:"+f,value,flag)
            for segment, group in [("Overall",current)]+list(current.groupby("segment")):
                met=performance(group.label,group.score,threshold,
                                reps=c["bootstrap_reps"] if segment=="Overall" else 0,
                                seed=seed+month)
                perf.append(dict(model=name,month=month,segment=segment,**met))
                if segment!="Overall":
                    continue
                ref_auc=ref_metrics[name]["auc"]
                drop=ref_auc-met["auc"]
                if met["label_count"] < c["minimum_labels"] or not np.isfinite(drop):
                    signal="Insufficient outcomes"
                else:
                    signal=alert_status(drop,c["auc_drop_amber"],c["auc_drop_red"])
                    maybe_issue(name,month,"AUC drop",drop,signal)
                reviews.append(dict(model=name,month=month,label_count=met["label_count"],
                                    reference_auc=ref_auc,current_auc=met["auc"],auc_drop=drop,
                                    review_signal=signal,interpretation=(
                                    "Investigate outcomes, selection and data; not proof of concept drift")))
            cal.extend(dict(model=name,month=month,**row)
                       for row in calibration_table(batch.label,scores))
    frames={}
    for name,rows in [("monitoring",drift),("performance",perf),
                      ("calibration",cal),("data_quality",quality),("model_registry",registry),
                      ("concept_review",reviews)]:
        columns = ["model","month","band","records","observed","predicted"] if name=="calibration" else None
        frames[name]=write_frame(root,name,rows,columns)
    issue_df=pd.DataFrame(issues,columns=ISSUE_COLS)
    issue_df.to_csv(root/"alerts.csv",index=False)
    persist(root,run_id,dataset,frames,issue_df)
    (root/"latest_run.txt").write_text(run_id)
    for name in list(frames)+["alerts"]:
        (run_dir/f"{name}.csv").write_bytes((root/f"{name}.csv").read_bytes())
    report=generate_report(root)
    if use_mlflow:
        log_mlflow(root,run_id,c,registry,frames)
    print(f"Completed {len(models)} models × {c['monitoring_cycles']} cycles")
    print(f"Dataset: {dataset}; training/reference/pool: {len(train)}/{len(reference)}/{len(pool)}")
    print(f"Run: {run_id}; issues: {len(issue_df)}; output: {root}")
    print(f"Report: {report}")
    return root

def log_mlflow(root,run_id,config,registry,frames):
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{(Path(root)/'mlflow.sqlite').resolve()}")
    mlflow.set_experiment("RiskMonitor AI")
    for model in registry:
        with mlflow.start_run(run_name=f"{run_id}-{model['model']}"):
            mlflow.log_params({**config,"dataset":model["dataset"],"model":model["model"],
                               "training_records":model["training_records"]})
            for k in ("reference_auc","reference_brier"):
                if np.isfinite(model[k]):
                    mlflow.log_metric(k,float(model[k]))
            subset=frames["performance"]
            subset=subset[(subset.model==model["model"]) & (subset.segment=="Overall")]
            for _,row in subset.iterrows():
                for metric in ("auc","gini","brier"):
                    if np.isfinite(row[metric]):
                        mlflow.log_metric(metric,float(row[metric]),step=int(row.month))
            mlflow.log_artifact(str(Path(root)/"runs"/run_id/f"{model['model']}.joblib"))
            mlflow.log_artifact(str(Path(root)/"runs"/run_id/"config_used.json"))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--uci",action="store_true",help="Fetch UCI dataset 350 and train XGBoost challenger.")
    p.add_argument("--config",default=str(CONFIG_PATH))
    p.add_argument("--output-base",default="artifacts/custom")
    p.add_argument("--mlflow",action="store_true",help="Optional local MLflow experiment tracking.")
    args=p.parse_args()
    run_monitoring(args.uci,args.config,args.output_base,args.mlflow)

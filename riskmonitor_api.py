"""Optional read-only local API: python -m uvicorn riskmonitor_api:app --host 127.0.0.1 --port 8000"""
from pathlib import Path
from typing import Literal
import json
import pandas as pd
from fastapi import FastAPI, HTTPException
from riskmonitor_store import read_issues, read_runs

app=FastAPI(title="RiskMonitor AI",description="Read-only local portfolio demo")
Dataset=Literal["synthetic","uci"]
def root_for(dataset):
    root=Path("artifacts/custom")/dataset
    if not (root/"latest_run.txt").exists():
        raise HTTPException(404,"Run monitoring first.")
    return root

def records(df):
    return json.loads(df.to_json(orient="records"))

@app.get("/health")
def health():
    return {"status":"ok","scope":"local demo"}

@app.get("/runs")
def runs(dataset:Dataset="synthetic"):
    return records(read_runs(root_for(dataset)))

@app.get("/monitoring")
def monitoring(dataset:Dataset="synthetic",model:str|None=None,month:int|None=None):
    df=pd.read_csv(root_for(dataset)/"monitoring.csv")
    if model is not None: df=df[df.model==model]
    if month is not None: df=df[df.month==month]
    return records(df)

@app.get("/issues")
def issues(dataset:Dataset="synthetic"):
    root=root_for(dataset)
    return records(read_issues(root,(root/"latest_run.txt").read_text().strip()))

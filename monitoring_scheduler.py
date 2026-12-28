"""One-shot automation entry point; intended for manual run, cron or CI.
Does NOT install a recurring job or train/deploy a production model.
"""
import argparse
from monitoring_custom import run_monitoring

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--uci",action="store_true")
    p.add_argument("--mlflow",action="store_true")
    args=p.parse_args()
    run_monitoring(use_uci=args.uci,use_mlflow=args.mlflow)

"""Generate an offline, shareable HTML report from calculated results."""
from pathlib import Path
from html import escape
import pandas as pd
from riskmonitor_store import read_issues

def generate_report(root):
    root = Path(root)
    drift = pd.read_csv(root / "monitoring.csv")
    performance = pd.read_csv(root / "performance.csv")
    registry = pd.read_csv(root / "model_registry.csv")
    quality = pd.read_csv(root / "data_quality.csv")
    review = pd.read_csv(root / "concept_review.csv")
    current_run = (root / "latest_run.txt").read_text().strip()
    issues = read_issues(root, current_run)
    latest = int(drift.month.max())
    latest_drift = drift[drift.month == latest]
    latest_perf = performance[(performance.month == latest) &
                              (performance.segment == "Overall")]
    dataset = escape(str(registry.dataset.iloc[0]))
    tables = [
        ("Model inventory", registry),
        ("Latest drift indicators", latest_drift),
        ("Latest performance and outcome availability", latest_perf),
        ("Data quality", quality),
        ("Outcome-based review signals", review.tail(8)),
        ("Current run issue register", issues),
    ]
    sections = "".join(
        f"<h2>{escape(title)}</h2>{df.to_html(index=False, escape=True, float_format=lambda x: f'{x:.4f}')}"
        for title, df in tables)
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>RiskMonitor AI — monitoring report</title>
<style>body{{font:15px system-ui;max-width:1280px;margin:32px auto;padding:16px;color:#18283d}}
h1,h2{{color:#18314e}} .summary{{background:#eef4f8;padding:16px;border-radius:8px}}
table{{border-collapse:collapse;width:100%;font-size:12px;display:block;overflow-x:auto}}
th,td{{padding:7px;border-bottom:1px solid #dbe4ec;text-align:left}}th{{background:#edf2f7}}
.note{{border-left:4px solid #c47a12;padding:12px;background:#fff7e8}}</style>
<h1>RiskMonitor AI — monitoring report</h1>
<p>Dataset: {dataset} | Run: {escape(current_run)} | Latest cycle: {latest}</p>
<div class="summary">Models: {len(registry)} · Latest red drift flags:
{(latest_drift.alert == 'Red').sum()} · Latest amber drift flags:
{(latest_drift.alert == 'Amber').sum()} · Run issues: {len(issues)}</div>
<p class="note">Portfolio demonstration: monitoring cycles are simulated from held-out records.
Thresholds are illustrative, not regulatory requirements. A drift flag does not prove concept drift.
Unknown outcomes are not treated as zero. No automatic retraining or deployment is performed.</p>
{sections}</html>"""
    destination = root / "executive_monitoring_report.html"
    destination.write_text(html, encoding="utf-8")
    return destination

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["synthetic", "uci"], default="synthetic")
    a = p.parse_args()
    print(generate_report(Path("artifacts/custom") / a.dataset))

"""Streamlit dashboard for RiskMonitor AI's generated outputs."""
from pathlib import Path
import pandas as pd
import streamlit as st
from riskmonitor_store import read_issues, read_runs, read_audit, update_issue, STATUSES, DECISIONS
from riskmonitor_report import generate_report

st.set_page_config(page_title="RiskMonitor AI",layout="wide")
st.title("RiskMonitor AI")
st.caption("Model risk monitoring • portfolio demonstration")
dataset=st.sidebar.selectbox("Dataset",["synthetic","uci"])
root=Path("artifacts/custom")/dataset
required=["monitoring","performance","calibration","data_quality","model_registry","concept_review"]
if not all((root/f"{n}.csv").exists() for n in required) or not (root/"latest_run.txt").exists():
    st.warning("Run python monitoring_custom.py first (add --uci for UCI).")
    st.stop()
runs=read_runs(root)
run_id=st.sidebar.selectbox("Run / model version",runs.run_id.tolist())
latest=(root/"latest_run.txt").read_text().strip()
source=root if run_id==latest else root/"runs"/run_id
drift,perf,cal,quality,registry,review=[pd.read_csv(source/f"{n}.csv") for n in required]
issues=read_issues(root,run_id)
model=st.sidebar.selectbox("Model",registry.model.tolist())
d=drift[drift.model==model]
p=perf[perf.model==model]
month=st.sidebar.selectbox("Monitoring cycle",sorted(d.month.unique()),index=d.month.nunique()-1)
current=d[d.month==month]
st.info("Simulated monitoring periods; no automatic retraining. Thresholds are illustrative.")
k=st.columns(5)
k[0].metric("Models",registry.model.nunique())
k[1].metric("Cycles",d.month.nunique())
k[2].metric("Red drift flags",int((current.alert=="Red").sum()))
k[3].metric("Amber drift flags",int((current.alert=="Amber").sum()))
row=quality[quality.month==month].iloc[0]
k[4].metric("Outcome labels",f"{int(row.labels_available)}/{int(row.records)}")
tabs=st.tabs(["Drift","Performance","Calibration","Data quality","Issue register","Model registry","Reports"])
with tabs[0]:
    st.subheader("Historical PSI / CSI")
    st.line_chart(d.pivot(index="month",columns="feature",values="psi"))
    st.caption("Score PSI and input-variable PSI; raw KS p-values are exploratory and not multiple-testing adjusted.")
    st.dataframe(current,width="stretch")
with tabs[1]:
    st.subheader("Champion–challenger: AUC")
    overall=perf[perf.segment=="Overall"]
    st.line_chart(overall.pivot(index="month",columns="model",values="auc"))
    st.subheader("Gini and Brier")
    st.line_chart(p[p.segment=="Overall"].set_index("month")[["gini","brier"]])
    st.dataframe(p[p.month==month],width="stretch")
    st.caption("AUC intervals use a simple bootstrap for overall labelled samples only.")
    st.subheader("Outcome-based investigation signals")
    st.dataframe(review[(review.model==model)&(review.month==month)],width="stretch")
with tabs[2]:
    st.subheader("Predicted vs observed outcome rates")
    eligible = cal[(cal.model == model) & (cal.month <= month)].copy()
    eligible = eligible.dropna(subset=["predicted", "observed", "records"])
    eligible = eligible[eligible.records > 0]
    current_cal = eligible[eligible.month == month]
    if current_cal.empty:
        st.warning(
            f"Cycle {month}: observed outcomes are not available for calibration. "
            "Current-cycle calibration and Brier score remain unavailable."
        )
        if not eligible.empty:
            show_month = int(eligible.month.max())
            st.info(f"Showing historical calibration for cycle {show_month}, not cycle {month}.")
        else:
            show_month = None
    else:
        show_month = int(month)

    if show_month is None:
        st.info("No labelled calibration results are available through this cycle.")
    else:
        subset = eligible[eligible.month == show_month].sort_values("predicted").copy()
        n = int(subset.records.sum())
        predicted = (subset.predicted * subset.records).sum() / n
        observed = (subset.observed * subset.records).sum() / n
        ece = ((subset.predicted - subset.observed).abs() * subset.records).sum() / n
        match = p[(p.month == show_month) & (p.segment == "Overall")]
        brier = match.brier.iloc[0] if not match.empty else float("nan")
        st.markdown(f"**Calibration for cycle {show_month} — {n:,} labelled records**")
        cols = st.columns(3)
        cols[0].metric("Mean predicted default rate", f"{predicted:.2%}")
        cols[1].metric("Observed default rate", f"{observed:.2%}")
        cols[2].metric("Observed − predicted", f"{(observed - predicted)*100:+.2f} pp")
        cols2 = st.columns(2)
        cols2[0].metric("Brier score", f"{brier:.4f}" if pd.notna(brier) else "Unavailable")
        cols2[1].metric("Expected calibration error (ECE)", f"{ece:.2%}")
        st.caption("Brier score and ECE: lower is better. ECE is weighted by the number of labelled records in each probability band.")
        st.subheader("Reliability diagram")
        # Add the reference endpoints; do not invent observed points.
        plot = subset[["predicted", "observed"]].rename(columns={
            "predicted": "Mean predicted probability", "observed": "Observed default rate"
        })
        ideal = "Perfect calibration"
        plot[ideal] = plot["Mean predicted probability"]
        endpoints = pd.DataFrame({"Mean predicted probability": [0.0, 1.0],
                                  "Observed default rate": [float("nan"), float("nan")],
                                  ideal: [0.0, 1.0]})
        plot = pd.concat([plot, endpoints], ignore_index=True).sort_values("Mean predicted probability")
        st.line_chart(plot, x="Mean predicted probability",
                      y=["Observed default rate", ideal])
        st.caption("The diagonal represents perfect calibration; observed values far from it indicate miscalibration. Only occupied bands with known outcomes are plotted.")
        st.subheader("Calibration by probability band")
        display = subset[["band", "records", "predicted", "observed"]].copy()
        display["gap_pp"] = (display.observed - display.predicted) * 100
        display["predicted"] = (display.predicted * 100).round(2)
        display["observed"] = (display.observed * 100).round(2)
        display["gap_pp"] = display["gap_pp"].round(2)
        st.dataframe(display.rename(columns={
            "band": "Probability band", "records": "Labelled records",
            "predicted": "Predicted (%)", "observed": "Observed (%)",
            "gap_pp": "Observed − predicted (pp)"
        }), width="stretch")
        st.subheader("Calibration history")
        history = p[(p.segment == "Overall") & (p.month <= month)].copy()
        history = history.set_index("month").sort_index()
        st.line_chart(history[["predicted_default_rate", "observed_default_rate"]].rename(columns={
            "predicted_default_rate": "Predicted", "observed_default_rate": "Observed"
        }))
        st.caption("History compares rates on matched labelled records. Missing labels are not interpreted as zero defaults; unlabelled cycles remain missing.")
with tabs[3]:
    st.subheader("Schema and data quality history")
    st.dataframe(quality,width="stretch")
    st.caption("Checks cover missing input fields, duplicate sampled row IDs, and label coverage. No production data validation is claimed.")
with tabs[4]:
    st.subheader("Persistent governance issue register")
    filtered=issues[issues.model==model]
    st.dataframe(filtered,width="stretch")
    if filtered.empty:
        st.success("No triggered issues for this model and run.")
    else:
        issue_id=st.selectbox("Select issue for human review",filtered.issue_id.tolist())
        selected=filtered[filtered.issue_id==issue_id].iloc[0]
        with st.form("issue_review"):
            owner=st.text_input("Issue owner",value=str(selected.owner or ""))
            due=st.text_input("Due date (YYYY-MM-DD)",value=str(selected.due_date or ""))
            status=st.selectbox("Status",STATUSES,index=STATUSES.index(selected.status))
            decision=st.selectbox("Review decision",DECISIONS,index=DECISIONS.index(selected.decision))
            notes=st.text_area("Evidence and review notes",value=str(selected.notes or ""))
            submitted=st.form_submit_button("Save review")
        if submitted:
            try:
                from datetime import date
                if due.strip(): date.fromisoformat(due.strip())
                update_issue(root,issue_id,owner,due,status,decision,notes)
                st.success("Saved to SQLite with an audit entry.")
                st.rerun()
            except ValueError as e:
                st.error(str(e))
        st.download_button("Download issue register",filtered.to_csv(index=False).encode(),
                           "issue_register.csv","text/csv")
    with st.expander("Governance audit history"):
        audit=read_audit(root)
        st.dataframe(audit[audit.issue_id.isin(issues.issue_id)],width="stretch")
with tabs[5]:
    st.subheader("Versioned model inventory")
    st.dataframe(registry,width="stretch")
    st.dataframe(runs,width="stretch")
with tabs[6]:
    st.subheader("Download calculated results")
    for name,frame in [("monitoring",d),("performance",p),("calibration",cal[cal.model==model]),
                       ("data_quality",quality),("concept_review",review[review.model==model])]:
        st.download_button(f"Download {name.replace('_',' ')} CSV",
                           frame.to_csv(index=False).encode(),f"{name}.csv","text/csv",key=name)
    if run_id==latest:
        if st.button("Regenerate executive HTML report with latest reviews"):
            generate_report(root)
        report=root/"executive_monitoring_report.html"
        if report.exists():
            st.download_button("Download executive HTML report",report.read_bytes(),
                               report.name,"text/html")
    else:
        st.caption("Executive report regeneration is available for the latest run; CSV history is available for all runs.")

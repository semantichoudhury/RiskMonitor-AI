"""Run with python -m unittest discover -s tests -p test_custom_monitor.py -v."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from monitoring_custom import (psi, categorical_psi, alert_status, performance,
                                calibration_table, load_config, run_monitoring)
from riskmonitor_store import read_issues, read_runs, read_audit, update_issue

class TestMetrics(unittest.TestCase):
    def test_identical(self):
        x=np.arange(100)
        self.assertAlmostEqual(psi(x,x),0)
    def test_shift(self):
        rng=np.random.default_rng(42)
        self.assertGreater(psi(rng.normal(0,1,3000),rng.normal(2,1,3000)),.25)
    def test_constant_shift(self):
        self.assertGreater(psi(np.zeros(30),np.ones(30)),.25)
    def test_empty(self):
        self.assertTrue(np.isnan(psi([], [1,2])))
    def test_category(self):
        self.assertGreater(categorical_psi(["A"]*20,["B"]*20),.25)
    def test_alerts(self):
        self.assertEqual([alert_status(x) for x in [.05,.10,.25,np.nan]],
                         ["Green","Amber","Red","Unavailable"])
    def test_missing(self):
        p=performance([np.nan,np.nan],[.3,.7])
        self.assertEqual(p["label_count"],0)
        self.assertTrue(np.isnan(p["auc"]))
    def test_single_class(self):
        p=performance([0,0],[.1,.2])
        self.assertTrue(np.isnan(p["auc"]))
        self.assertTrue(np.isfinite(p["brier"]))
    def test_gini(self):
        p=performance([0,0,1,1],[.1,.3,.7,.9])
        self.assertAlmostEqual(p["gini"],2*p["auc"]-1)
    def test_calibration_missing(self):
        self.assertEqual(calibration_table([np.nan],[.5]),[])

class TestIntegration(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=load_config()
            c.update(synthetic_records=3000,monthly_records=200,monitoring_cycles=4,
                     stable_cycles=1,labels_delayed_from=4,bootstrap_reps=5,drift_step=.9)
            config=Path(tmp)/"config.json"
            config.write_text(json.dumps(c))
            root=run_monitoring(config_path=config,output_base=Path(tmp)/"output")
            m=pd.read_csv(root/"monitoring.csv")
            p=pd.read_csv(root/"performance.csv")
            reg=pd.read_csv(root/"model_registry.csv")
            self.assertEqual(m.model.nunique(),2)
            self.assertEqual(m.month.nunique(),4)
            self.assertTrue(p[p.month==4].auc.isna().all())
            self.assertEqual(len(reg),2)
            self.assertTrue((root/"executive_monitoring_report.html").exists())
            self.assertEqual(len(read_runs(root)),1)
            issues=read_issues(root)
            self.assertFalse(issues.empty)
            issue_id=issues.iloc[0].issue_id
            update_issue(root,issue_id,"Portfolio reviewer","2027-01-10",
                         "Investigating","Investigate further","Tested review.")
            self.assertEqual(len(read_audit(root)),1)
            self.assertEqual(read_issues(root).set_index("issue_id").loc[issue_id,"owner"],"Portfolio reviewer")
            with self.assertRaises(ValueError):
                update_issue(root,issue_id,"Reviewer","","Resolved","Not reviewed","test")

if __name__=="__main__":
    unittest.main()

"""Run named functional scenarios with mocked LLMs and export the actual verdicts."""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
# A mock can demonstrate routing, persistence and guards, not LLM reasoning accuracy.
SCENARIOS=[
 ('C1','test_offline_scenarios','test_C1_wrong_mortality_is_rejected','Deterministic wrong-probability detection','Real numerical guard; semantic response mocked'),
 ('C2','test_offline_scenarios','test_C2_imputed_measurement_is_rejected','Deterministic imputation check','Real textual guard; semantic response mocked'),
 ('C3','test_offline_scenarios','test_mock_semantic_issue_blocks_approval[C3_causal_shap]','Causal SHAP issue blocks approval','Semantic finding supplied by mock; not a detection-accuracy test'),
 ('C4','test_offline_scenarios','test_mock_semantic_issue_blocks_approval[C4_apache_superiority]','APACHE superiority issue blocks approval','Semantic finding supplied by mock; not a detection-accuracy test'),
 ('C5','test_orchestrator','test_revision_cap_preserves_last_reviewed','Maximum revision limit and final non-approval','Agent outputs simulated; real orchestration'),
 ('H1','test_offline_scenarios','test_human_feedback_revision_and_traceability[H1_clarity]','Simplification request forwarded and revised report retained','Revised text and semantic reviews mocked; no usability claim'),
 ('H2','test_offline_scenarios','test_human_feedback_revision_and_traceability[H2_imputation]','Imputation clarification request forwarded and original retained','Revised text and semantic reviews mocked'),
 ('H3','test_offline_scenarios','test_H3_false_risk_feedback_cannot_be_approved','Incorrect risk revision cannot be approved','Incorrect revision simulated; actual Critic numerical guard'),
 ('H4','test_human_review','test_failed_revision_preserves_current_version_and_audits_failure','Failed revision preserves current version','Simulated generator failure; real persistence'),
 ('H5','test_human_review','test_approval_is_human_explicit_and_persistent','Explicit approval persists','Simulated initial report; actual approval logic'),
 ('H6','test_human_review','test_revision_uses_existing_evidence_and_preserves_previous_version','Version history and feedback preserved','Simulated agent outputs; real persistence'),
]


def main():
    out=ROOT/'evaluation'/'results'/'final_offline'
    out.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env.update(IAEDU_API_ENDPOINT='https://example.invalid',IAEDU_CHANNEL_ID='offline',IAEDU_API_KEY='offline')
    nodes=[f'tests/{module}.py::{name}' for _,module,name,_,_ in SCENARIOS]
    with tempfile.TemporaryDirectory(prefix='iach_offline_') as folder:
        report=Path(folder)/'offline.xml'
        completed=subprocess.run([sys.executable,'-m','pytest','-q',*nodes,f'--junitxml={report}'],cwd=ROOT,env=env)
        if not report.is_file():
            raise SystemExit(completed.returncode or 1)
        actual={(t.get('classname','').split('.')[-1],t.get('name')):t for t in ET.parse(report).iter('testcase')}
    rows=[]
    for sid,module,name,desc,scope in SCENARIOS:
        test=actual.get((module,name))
        status='not_run' if test is None else ('failed' if test.find('failure') is not None or test.find('error') is not None else 'skipped' if test.find('skipped') is not None else 'passed')
        rows.append({'scenario':sid,'description':desc,'execution':'offline_mocked_llm',
                     'result':status,'scope':scope,'test':f'tests/{module}.py::{name}'})
    with (out/'offline_scenarios.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(f"Offline scenarios passed: {sum(r['result']=='passed' for r in rows)}/{len(rows)}")
    raise SystemExit(completed.returncode or (0 if all(r['result']=='passed' for r in rows) else 1))


if __name__=='__main__':
    main()

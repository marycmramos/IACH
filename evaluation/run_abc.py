"""Run paired A/B/C experiments in a fresh directory, without modifying human reviews."""
from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from random import Random
from uuid import uuid4

from evaluation import compare_agents as audit
from orchestration import orchestrator as orch
from agents.single_agent import single_agent as sa

ROOT = Path(__file__).resolve().parents[1]
ARM_FILES = {'A': 'single_agent', 'B': 'explanation_B', 'C': 'explanation'}
CRITERIA = ('factual_consistency', 'shap_alignment', 'completeness', 'clarity', 'evidence_grounding')


def same_prediction_evidence(result: dict, severity: dict) -> bool:
    """Check the complete saved numerical metadata, not just narrative mentions."""
    def canonical(obj):
        data = deepcopy({key: obj.get(key) for key in
                         ('mortality_prediction', 'shap_explanation', 'apache_comparison')})
        shap = data.get('shap_explanation')
        if isinstance(shap, dict) and shap.get('unit') == 'log_odds':
            shap['unit'] = 'log-odds'
        return data
    return canonical(result) == canonical(severity)


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_review(run, reports, seed):
    """Separate report texts from the architecture key for blinded team scoring."""
    items = list(reports)
    Random(seed).shuffle(items)
    texts, key, scores = [], [], []
    for number, item in enumerate(items, start=1):
        rid = f'R{number:04d}'
        texts.append({'review_id': rid, 'episode_id': item['episode_id'], 'report': item['report']})
        key.append({'review_id': rid, 'episode_id': item['episode_id'],
                    'architecture': item['architecture'], 'generation_status': item['generation_status']})
        scores.append({'review_id': rid, 'episode_id': item['episode_id'],
                       **{name: '' for name in CRITERIA}, 'notes': ''})
    orch.save_json(run / 'review_reports.json', {'reports': texts})
    write_csv(run / 'review_key.csv', key, ['review_id','episode_id','architecture','generation_status'])
    write_csv(run / 'manual_abc_evaluation.csv', scores, ['review_id','episode_id',*CRITERIA,'notes'])


def numerical_reference(pid):
    """Keep the baseline executable even if specialized LLM stages fail."""
    from agents.severity.severity_agent import run_severity_agent
    from agents.severity.apache_loader import load_apache
    try:
        apache = load_apache(pid)
    except FileNotFoundError:
        apache = None
    return run_severity_agent({"patientunitstayid": pid,
                               "features": orch.load_ml_features(pid),
                               "agent_results": {}, "apache_result": apache},
                              llm_client=None)


def run_experiment(ids, max_revisions=2, seed=42):
    splits = audit._splits()
    if not ids or len(set(ids)) != len(ids) or any(splits.get(str(i)) != 'test' for i in ids):
        raise ValueError('Provide distinct episode IDs from the held-out test split')
    if isinstance(max_revisions, bool) or not isinstance(max_revisions, int) or not 0 <= max_revisions <= 10:
        raise ValueError('max_revisions must be an integer between 0 and 10')
    run = ROOT / 'outputs' / 'abc_experiments' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    old_out, old_patients = orch.OUTPUT_DIR, audit.PATIENTS
    orch.OUTPUT_DIR = audit.PATIENTS = run / 'patients'
    manifest, approved_rows, all_rows, reports = [], [], [], []
    try:
        for pid in ids:
            record = {'episode_id': pid, 'split': 'test', 'A': 'not_run', 'B': 'not_run', 'C': 'not_run',
                      'critic_status': None, 'stop_reason': None, 'included_in_approved_audit': False}
            manifest.append(record)
            try:
                try:
                    state = orch.run_orchestrator(pid, max_revisions=max_revisions, capture_initial_explanation=True)
                except Exception as exc:
                    record['pipeline_error_type'] = type(exc).__name__
                    state = {}
                folder = orch.patient_folder(pid)
                cycle = state.get('review_cycle') or {}
                record['stop_reason'] = cycle.get('stop_reason')
                record['critic_status'] = (state.get('critic') or {}).get('status')
                record['revisions_used'] = cycle.get('revisions_used')
                record['C'] = 'approved' if state.get('status') == 'success' and record['critic_status'] == 'approved' else 'not_approved_or_incomplete'
                # B is captured before Critic is invoked (even if review fails).
                initial = folder / 'explanation_B.json'
                if initial.is_file():
                    record['B'] = json.loads(initial.read_text(encoding='utf-8'))['result'].get('status')
                severity = state.get('severity') or {}
                if severity.get('status') != 'success':
                    severity = numerical_reference(pid)
                    record['reference_source'] = 'deterministic_fallback'
                    orch.save_json(folder / 'severity_reference.json', {'patientunitstayid': pid, 'result': severity})
                else:
                    record['reference_source'] = 'shared_pipeline_severity'
                if severity.get('status') == 'success':
                    a = sa.run_single_agent(pid, severity_result=severity)
                    orch.save_json(folder / 'single_agent.json', {'patientunitstayid': pid, 'result': a, 'created_at': orch.now()})
                    record['A'] = a.get('status')
                    try:
                        evidence, _ = sa._payload(pid, severity)
                        orch.save_json(run / 'review_evidence' / f'{pid}.json', evidence)
                    except Exception as exc:
                        record['review_evidence_error'] = type(exc).__name__
                    evidence_checks = []
                    for arm, file in ARM_FILES.items():
                        obj = audit._read_result(str(pid), file)
                        if obj is None:
                            continue
                        same = same_prediction_evidence(obj, severity)
                        evidence_checks.append(same)
                        checks = audit._inspect(obj, severity)
                        all_rows.append({'episode_id': pid, 'architecture': arm,
                                         'generation_status': record[arm],
                                         'numerical_evidence_matches': same, **checks})
                        if (isinstance(obj.get('explanation'), dict) and
                                (run / 'review_evidence' / f'{pid}.json').is_file()):
                            reports.append({'episode_id': pid, 'architecture': arm,
                                            'generation_status': record[arm], 'report': obj['explanation']})
                    record['all_three_numerical_evidence_matches'] = len(evidence_checks) == 3 and all(evidence_checks)
                # Existing audit is restricted to complete approved trios. The separate
                # manifest and all-available audit retain failures and unapproved reports.
                if record.get('all_three_numerical_evidence_matches'):
                    case_rows = audit.compare(str(pid), 'test')
                    approved_rows.extend(case_rows)
                    record['included_in_approved_audit'] = len(case_rows) == 3
            except Exception as exc:
                record['error_type'] = type(exc).__name__
            finally:
                orch.save_json(run / 'manifest.json', {'max_revisions': max_revisions, 'review_seed': seed, 'episodes': manifest})
        if approved_rows:
            write_csv(run / 'comparison_A_B_C.csv', approved_rows, list(approved_rows[0]))
        if all_rows:
            write_csv(run / 'technical_all_available.csv', all_rows, list(all_rows[0]))
        export_review(run, reports, seed)
    finally:
        orch.OUTPUT_DIR, audit.PATIENTS = old_out, old_patients
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--patient-ids', nargs='+', type=int, required=True)
    parser.add_argument('--max-revisions', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42, help='Blinding order seed, not LLM sampling seed')
    parser.add_argument('--confirm-live-test', action='store_true')
    args = parser.parse_args()
    if not args.confirm_live_test:
        parser.error('This experiment calls IAedu. Pass --confirm-live-test to proceed.')
    print('Experiment saved:', run_experiment(args.patient_ids, args.max_revisions, args.seed))


if __name__ == '__main__':
    main()

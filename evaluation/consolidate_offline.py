"""Consolidate saved A/B/C runs and make figures without contacting an LLM.

The pilot and one full-sample expansion attempt must be specified explicitly.
Never pool repeated attempts or replace missing reports with a different run.
Raw review materials remain under ignored outputs/; aggregate results are separate.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CRITERIA = ('factual_consistency', 'shap_alignment', 'completeness', 'clarity', 'evidence_grounding')
ARMS = ('A', 'B', 'C')
PILOT = '20261201T122928Z_1b38da41'
EXPANSION = '20261201T131152Z_8774f97e'


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def run_data(folder):
    manifest = load_json(folder / 'manifest.json')
    episodes = {str(e['episode_id']): e for e in manifest['episodes']}
    if len(episodes) != len(manifest['episodes']):
        raise ValueError(f'Duplicate episodes in {folder.name}')
    key = {r['review_id']: r for r in read_csv(folder / 'review_key.csv')}
    texts = {r['review_id']: r for r in load_json(folder / 'review_reports.json')['reports']}
    ratings = {r['review_id']: r for r in read_csv(folder / 'manual_abc_evaluation.csv')}
    audit = {(r['episode_id'], r['architecture']): r for r in read_csv(folder / 'technical_all_available.csv')}
    if set(key) != set(texts) or set(key) != set(ratings):
        raise ValueError(f'Inconsistent review IDs in {folder.name}')
    reports = {}
    for rid, item in key.items():
        pid, arm = item['episode_id'], item['architecture']
        if pid not in episodes or arm not in ARMS or (pid, arm) in reports:
            raise ValueError(f'Invalid or repeated report in {folder.name}')
        if str(texts[rid]['episode_id']) != pid or ratings[rid]['episode_id'] != pid:
            raise ValueError('Episode mismatch in review packet')
        if (pid, arm) not in audit:
            raise ValueError('Missing technical audit')
        if not isinstance(texts[rid]['report'], dict):
            raise ValueError('Missing report text')
        row = ratings[rid]
        if any(row[c].strip() not in ('', '0', '1', '2') for c in CRITERIA):
            raise ValueError('Invalid qualitative rating')
        reports[pid, arm] = {'key': item, 'text': texts[rid], 'rating': row, 'audit': audit[pid, arm]}
    return episodes, reports


def paired_ids(episodes, reports):
    return [pid for pid, row in episodes.items()
            if row.get('all_three_numerical_evidence_matches') is True
            and all((pid, arm) in reports and reports[pid, arm]['audit']['numerical_evidence_matches'] == 'True'
                    for arm in ARMS)]


def audit_attempts(base):
    rows = []
    for p in sorted(base.glob('*/manifest.json')):
        data = load_json(p)
        cases = data.get('episodes', [])
        rate_limit_files = 0
        for f in (p.parent / 'patients').rglob('*.json'):
            # Count files containing the explicit message, not requests; copies may repeat errors.
            if 'rate limit reached (429)' in f.read_text(encoding='utf-8-sig').lower():
                rate_limit_files += 1
        rows.append({'run_id': p.parent.name, 'manifest_episodes': len(cases),
                     'numerically_matched_trios': sum(c.get('all_three_numerical_evidence_matches') is True for c in cases),
                     'critic_approved': sum(c.get('C') == 'approved' for c in cases),
                     'files_with_explicit_429_message': rate_limit_files,
                     'review_export_exists': (p.parent / 'review_reports.json').is_file()})
    return rows


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def make_figures(out, counts, pilot_scores, rounds, calibration_path):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    labels = ['A: Single-Agent', 'B: Multi-Agent', 'C: Multi-Agent + Critic']
    colors = ['#64748b', '#3979c5', '#22836a']
    fig, ax = plt.subplots(figsize=(7.1, 4.1))
    bars = ax.bar(labels, [counts['reports'][a] for a in ARMS], color=colors)
    ax.axhline(counts['requested_episodes'], color='#777777', ls='--', label='Planned episodes')
    ax.bar_label(bars, padding=4)
    ax.set(ylabel='Reports available', ylim=(0, counts['requested_episodes'] + 2),
           title='Report availability across selected attempts')
    ax.legend(loc='upper right', frameon=False)
    ax.tick_params(axis='x', labelsize=9)
    save_figure(fig, out / 'abc_report_availability.png')

    if all(pilot_scores[a] is not None for a in ARMS):
        fig, ax = plt.subplots(figsize=(7.1, 4.2))
        bars = ax.bar(labels, [pilot_scores[a] for a in ARMS], color=colors)
        ax.bar_label(bars, fmt='%.2f', padding=4)
        ax.set(ylim=(0, 10.8), ylabel='Mean score (out of 10)',
               title='Pilot qualitative assessment (3 episodes)')
        ax.text(.5, -.18, 'Exploratory LLM-assigned ratings; not independent clinical assessment.',
                transform=ax.transAxes, ha='center', fontsize=9)
        ax.tick_params(axis='x', labelsize=9)
        save_figure(fig, out / 'abc_pilot_qualitative.png')

    if rounds:
        fig, ax = plt.subplots(figsize=(6.3, 4.0))
        x = [r['round'] for r in rounds]
        bottom = [0] * len(x)
        for field, color, label in [('critical','#9e3434','Critical'), ('major','#d07c35','Major'), ('minor','#6194b7','Minor')]:
            values = [r[field] for r in rounds]
            ax.bar(x, values, bottom=bottom, color=color, label=label)
            bottom = [a+b for a,b in zip(bottom, values)]
        ax.set(xticks=x, xlabel='Review round', ylabel='Issues flagged by Critic',
               title='Real automatic review: pilot episode 1694608', ylim=(0, max(bottom)+1))
        ax.legend(frameon=False)
        save_figure(fig, out / 'critic_pilot_revisions.png')

    if calibration_path.is_file():
        bins = read_csv(calibration_path)
        x = [float(r['predicted']) for r in bins]; y = [float(r['observed']) for r in bins]
        limit = max(x + y)*1.12
        fig, ax = plt.subplots(figsize=(5.8, 4.7))
        ax.plot([0,limit],[0,limit],'--',color='#777777', label='Ideal calibration')
        ax.plot(x,y,'o-',color='#3979c5',label='Observed by quantile')
        ax.set(xlim=(0,limit),ylim=(0,limit),xlabel='Mean predicted probability',
               ylabel='Observed mortality frequency',title='Calibration on the held-out test set')
        ax.legend(frameon=False)
        save_figure(fig, out / 'calibration_24h_en.png')


def consolidate(root, pilot, expansion, out, review_out):
    base = root/'outputs'/'abc_experiments'
    folders = [base/pilot, base/expansion]
    if pilot == expansion:
        raise ValueError('Choose distinct pilot and expansion attempts')
    datasets = [run_data(p) for p in folders]
    if set(datasets[0][0]) & set(datasets[1][0]):
        raise ValueError('Selected runs overlap; do not double count episodes')
    out.mkdir(parents=True, exist_ok=True)
    attempt_rows = audit_attempts(base)
    write_csv(out/'attempts.csv', attempt_rows, list(attempt_rows[0]))
    case_rows, report_rows, paired = [], [], []
    pilot_scores = {a: [] for a in ARMS}
    review_items = []
    for folder, (episodes, reports) in zip(folders, datasets):
        complete = set(paired_ids(episodes, reports))
        for pid, row in episodes.items():
            available = {a: (pid,a) in reports for a in ARMS}
            case_rows.append({'run_id': folder.name, 'episode_id': pid,
                              **{f'{a}_available':available[a] for a in ARMS},
                              'paired':pid in complete, 'critic_status':row.get('critic_status'),
                              'stop_reason':row.get('stop_reason'), 'revisions_used':row.get('revisions_used')})
            if pid in complete:
                paired.append(pid)
            for a in ARMS:
                if not available[a]:
                    continue
                item = reports[pid,a]
                report_rows.append({'run_id':folder.name, **item['audit'], 'paired':pid in complete})
                if pid not in complete:
                    continue
                review_items.append((folder,pid,a,item))
                vals = [item['rating'][c].strip() for c in CRITERIA]
                if folder.name == pilot and all(vals):
                    pilot_scores[a].append(sum(map(int,vals)))
    write_csv(out/'selected_cases.csv',case_rows,list(case_rows[0]))
    write_csv(out/'technical_reports.csv',report_rows,list(report_rows[0]))
    counts = {'requested_episodes':len(case_rows), 'paired_episodes':len(paired),
              'paired_episode_ids':paired, 'reports':{a:sum(r[f'{a}_available'] for r in case_rows) for a in ARMS},
              'paired_critic_approved':sum(r['paired'] and r['critic_status']=='approved' for r in case_rows),
              'critic_approved_all_requested':sum(r['critic_status']=='approved' for r in case_rows),
              'pilot_qualitative_means':{a:mean(v) if v else None for a,v in pilot_scores.items()},
              'pilot_rated_counts':{a:len(v) for a,v in pilot_scores.items()},
              'selected_runs':[pilot,expansion],
              'note':'Pilot and one final full expansion attempt selected by run, not report quality. Earlier retries archived separately. C may be unapproved. No scores imputed; pilot ratings were assigned by an LLM.'}
    # Audit only selected matched trios; preserve all other technical rows separately.
    checks = ('sections_ok','mortality_ok','shap_units_ok','imputation_disclosed','apache_ok')
    summary_rows=[]
    for a in ARMS:
        rows=[r for r in report_rows if r['architecture']==a and r['paired']]
        summary_rows.append({'architecture':a,'reports':len(rows),
                             **{c:sum(r[c]=='True' for r in rows) for c in checks},
                             'shap_mentions':sum(int(r['shap_features_mentioned']) for r in rows),
                             'shap_supplied':sum(int(r['shap_features_supplied']) for r in rows),
                             'detected_technical_issues':sum(int(r['technical_issue_count']) for r in rows)})
    write_csv(out/'paired_technical_summary.csv',summary_rows,list(summary_rows[0]))
    sessions = []
    for path in sorted((root/'outputs'/'patients').glob('*/human_reviews/*/human_review.json')):
        obj = load_json(path)
        sessions.append({'status':obj.get('status'),
                         'versions':len(obj.get('versions', [])),
                         'human_revisions':sum(v.get('source')=='human_feedback' for v in obj.get('versions', []))})
    counts['saved_human_review_sessions'] = {
        'total':len(sessions), 'approved':sum(s['status']=='approved' for s in sessions),
        'pending':sum(s['status']=='pending' for s in sessions),
        'sessions_with_completed_human_revisions':sum(s['human_revisions']>0 for s in sessions)}
    write_json(out/'summary.json',counts)

    rounds=[]
    for path in sorted((folders[0]/'patients'/'1694608'/'revision_runs').glob('*/round_*.json')):
        obj=load_json(path); c=Counter(i['severity'] for i in obj['critic']['issues'])
        rounds.append({'round':obj['round'],'critical':c['critical'],'major':c['major'],'minor':c['minor'],
                       'critic_status':obj['critic']['status']})
    if rounds:
        write_csv(out/'critic_pilot_rounds.csv',rounds,list(rounds[0]))
    make_figures(out,counts,counts['pilot_qualitative_means'],rounds,root/'ml_model'/'results'/'calibration_bins_24h.csv')

    # New scoring packet with globally unique IDs; carry forward prior pilot scores only.
    # Do not silently overwrite any existing qualitative work.
    if review_out.exists() and any(review_out.iterdir()):
        print(f'Review packet preserved (already exists): {review_out}')
    else:
        review_out.mkdir(parents=True,exist_ok=True)
        Random(42).shuffle(review_items)
        key=[]; texts=[]; scores=[]
        for index,(folder,pid,arm,item) in enumerate(review_items,1):
            rid=f'F{index:04d}'
            key.append({'review_id':rid,'episode_id':pid,'architecture':arm,'generation_status':item['key']['generation_status'],
                        'source_run':folder.name,'source_review_id':item['key']['review_id']})
            texts.append({'review_id':rid,'episode_id':pid,'report':item['text']['report']})
            scores.append({'review_id':rid,'episode_id':pid,**{c:item['rating'][c] for c in CRITERIA},'notes':item['rating']['notes']})
            write_json(review_out/'review_evidence'/f'{pid}.json',load_json(folder/'review_evidence'/f'{pid}.json'))
        write_csv(review_out/'review_key.csv',key,list(key[0]))
        write_json(review_out/'review_reports.json',{'reports':texts})
        write_csv(review_out/'manual_abc_evaluation.csv',scores,list(scores[0]))
        write_json(review_out/'manifest.json',{'episodes':[{'episode_id':int(pid)} for pid in paired],
                   'selected_runs':[pilot,expansion], 'rating_note':'Existing pilot ratings carried forward; remaining ratings blank. LLM-assigned pilot ratings are provisional.'})
    return counts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',default=PILOT)
    parser.add_argument('--expansion',default=EXPANSION)
    parser.add_argument('--output',type=Path,default=ROOT/'evaluation'/'results'/'final_offline')
    parser.add_argument('--review-output',type=Path,default=ROOT/'outputs'/'final_review')
    args=parser.parse_args()
    print(json.dumps(consolidate(ROOT,args.pilot,args.expansion,args.output,args.review_output),indent=2))


if __name__=='__main__':
    main()

"""Summarize manually assigned 0–2 ratings; never score text using an LLM."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

CRITERIA = ('factual_consistency','shap_alignment','completeness','clarity','evidence_grounding')


def summarize(folder: Path) -> dict:
    def read(name):
        with (folder / name).open(newline='', encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    key_rows = read('review_key.csv')
    ratings = read('manual_abc_evaluation.csv')
    key = {row['review_id']: row for row in key_rows}
    if len(key) != len(key_rows) or len({r['review_id'] for r in ratings}) != len(ratings):
        raise ValueError('Duplicate review IDs')
    if set(key) != {r['review_id'] for r in ratings}:
        raise ValueError('Ratings and review key contain different IDs')
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    by_arm = {arm: [] for arm in 'ABC'}
    for row in ratings:
        ref = key[row['review_id']]
        if row['episode_id'] != ref['episode_id']:
            raise ValueError('Episode ID mismatch')
        values = []
        for name in CRITERIA:
            val = row[name].strip()
            if val and val not in ('0','1','2'):
                raise ValueError(f'Invalid rating in {row["review_id"]}: {name}')
            values.append(int(val) if val else None)
        by_arm[ref['architecture']].append((ref, values))
    result = {'selected_episodes': len(manifest['episodes']), 'arms': {}}
    complete_by_case = {}
    for arm, items in by_arm.items():
        for ref, vals in items:
            if None not in vals:
                complete_by_case.setdefault(ref['episode_id'], {})[arm] = vals
        completed = [vals for _,vals in items if None not in vals]
        result['arms'][arm] = {'reports_available_for_review':len(items), 'fully_rated_reports':len(completed),
                               'criterion_means': {name:mean([vals[i] for vals in completed]) if completed else None
                                                   for i,name in enumerate(CRITERIA)},
                               'mean_total_out_of_10':mean(map(sum,completed)) if completed else None}
    paired = [arms for arms in complete_by_case.values() if set(arms) == set('ABC')]
    result['fully_rated_paired_episodes'] = len(paired)
    result['paired_mean_total_out_of_10'] = {arm: mean(sum(case[arm]) for case in paired) if paired else None for arm in 'ABC'}
    result['note'] = 'Manual exploratory scores; missing ratings are not zero. C reports may be unapproved; see manifest and review key. Interpret paired means with sample size and failures.'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment_folder', type=Path)
    args = parser.parse_args()
    result = summarize(args.experiment_folder)
    path = args.experiment_folder/'manual_abc_summary.json'
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()

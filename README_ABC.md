# IACH — Single-Agent and paired A/B/C evaluation patch

Based on the uploaded project archive ending in `(6).zip`. Copy these files into the project root, keeping the directory paths. Overwrite only the corresponding files. No data, saved results, model files, or credentials are included. Keep your local `.env` and all existing files not included in this patch.

## Files

Replace:
- `agents/vital/vital_agent.py`
- `agents/single_agent/single_agent.py`
- `orchestration/orchestrator.py`
- `evaluation/compare_agents.py`
- `tests/test_vital.py`
- `tests/test_single_agent.py`
- `tests/test_orchestrator.py`
- `tests/test_compare_agents.py`

Add:
- `evaluation/run_abc.py`
- `evaluation/score_abc.py`
- `tests/test_run_abc.py`
- `tests/test_score_abc.py`

## Offline validation (project root)

```powershell
python -m pytest --cov=agents --cov=orchestration --cov=scripts --cov=ml_model --cov=evaluation.run_abc --cov=evaluation.score_abc --cov=evaluation.compare_agents --cov-report=term-missing
python -m agents.single_agent.single_agent 141765 --offline-test
```

In the isolated validation environment: 513 passed, 91% statement coverage for the extended scope, including the three evaluation modules; Single-Agent 96%, Vital Agent 98%, experiment runner 81%, score aggregation 80%, comparison audit 68%. The three previous case IDs were confirmed in the held-out test split and their Single-Agent input validation passed. No live IAedu calls were made.

## Generate the paired pilot (live IAedu)

Check the IAedu channel uses the intended model before executing. The following will make real API requests. Each run creates a fresh directory, so it does not overwrite existing patient sessions or old results.

```powershell
python -m evaluation.run_abc --patient-ids 141765 1694608 176730 --max-revisions 2 --confirm-live-test
```

The pilot is exploratory, not a representative sample. Decide the final sample selection and size before running a larger experiment. The same numerical evidence is shared; A sees deterministic candidate evidence directly, not specialized LLM selections. B is the exact initial multi-agent report before Critic review; C is the final reviewed report, if available. If specialized stages fail, A attempts a deterministic prediction independently. Failed cases remain in the manifest.

Outputs under `outputs/abc_experiments/<run_id>/`:
- `manifest.json`: all requested cases and generation/review outcomes, including failures.
- `patients/<episode>/`: raw pipeline artifacts, A, B and C reports and Critic revision history.
- `comparison_A_B_C.csv`: technical audit for complete approved matched trios (only produced if any).
- `technical_all_available.csv`: checks on available successful report outputs, including unapproved C (only produced if any).
- `review_evidence/<episode>.json`: shared deterministic evidence and model reference for manual scoring.
- `review_reports.json`: report text and randomized review ID, without architecture label.
- `manual_abc_evaluation.csv`: blank scoring grid; fill by reviewing the report and matching evidence.
- `review_key.csv`: mapping from review ID to architecture and generation status. Keep separate from reviewers until scoring is complete.

Report quality and Critic approval are distinct. A generated but unapproved C may be evaluated for textual quality but is not an approved system output. Always report the full manifest denominators; the approved-trio audit alone would hide failures. The model metadata equality check is distinct from narrative correctness. The scoring CSV does not contain invented scores.

## Manual scoring

Use the same rubric for each report. Proposed scale (not a clinical validation instrument): 0 = insufficient, 1 = partial, 2 = good. Record a short justification in notes. Incomplete ratings are excluded from means, not counted as zero. Evaluate factual consistency against the supplied observations, SHAP alignment against the model feature directions and log-odds, completeness against relevant evidence, clarity of the narrative, and evidence grounding of claims and uncertainty. Keep the key away from reviewers. Reports may contain stylistic clues despite masking architecture labels; this is exploratory team evaluation, not a clinician user study.

After scoring, run (replace `<run_id>` with the actual folder name):

```powershell
python -m evaluation.score_abc "outputs/abc_experiments/<run_id>"
```

The script writes `manual_abc_summary.json` with per-configuration counts and means, and paired total means for fully scored trios. A C report may be unapproved; consult the manifest and key when interpreting results. Scores alone do not establish clinical validity.

No change to the original XGBoost model, training data or human review workflow is needed. The Vital Agent now maps the prepared `sao2_*` column names to its existing `spo2_*` naming convention; the model retains its original `sao2_*` feature names. Reference-range classifications remain disabled. Regenerate A/B/C outputs rather than mixing results from earlier versions. Live Critic and human revision experiments remain separate tasks; do not treat these offline tests as their results.

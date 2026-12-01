# IACH — pre-merge offline validation and result consolidation

This small additive patch was prepared against the project archive ending in `(7).zip`. It does not change the clinical agents, prompts, model, original data, or saved live runs. It does not require the IAedu service.

## Install

Copy the archive contents to the project root (preserving paths). The `.env.example` contains only empty keys; keep your existing private `.env` locally. Remove the misspelled `.env.exmple` if present. `tests/try_explanation.py` is identical to `tests/test_explanation.py` except for the final newline and is not collected by normal pytest discovery; remove only the redundant `try_explanation.py`.

```powershell
git rm tests/try_explanation.py
if (Test-Path .env.exmple) { Remove-Item .env.exmple }
python -m evaluation.consolidate_offline
python -m evaluation.run_offline_validation
python -m pytest --cov=agents --cov=orchestration --cov=scripts --cov=ml_model --cov=evaluation --cov-report=term-missing
```

The first command assumes the redundant file still exists and is tracked. If already removed, skip it. The consolidation uses the saved local experiment directories. The scenario runner explicitly supplies dummy credentials to subprocesses; new tests use injected responses, and the scenario test module blocks actual HTTP requests. The full test suite is intended to run offline; no API calls are needed.

## Scope and reproducibility

The selected runs are the original pilot `20261201T122928Z_1b38da41` and the last full 12-episode expansion attempt `20261201T131152Z_8774f97e`. This is a retrospective, attempt-level selection rule, not a pre-registered sampling plan. Intermediate retries (including successful runs of some repeated episodes) are not pooled with the selected attempts; their manifests remain archived and are summarized in `attempts.csv`. The same 15 intended episodes yield 24 available review reports (8 per configuration), of which 21 belong to seven complete numerical-evidence-matched trios. Six of these seven C reports were approved. The unapproved C report remains included as a generated narrative; it is not an approved output. Eight intended episodes have no matched trio. Do not equate missing reports with a qualitative score of zero or interpret the observed complete-case subset as representative. The number of manifest entries in interrupted runs may be smaller than the intended request count. `files_with_explicit_429_message` counts saved JSON files containing the literal message, not distinct API requests. The exact upstream quota or rate-limiting mechanism is unknown.

`evaluation/results/final_offline/` contains aggregate results, technical check tables, functional scenario outcomes and four figures, with labels in English. The calibration figure uses saved quantile bin values rather than retraining or recalibrating the model. The qualitative figure still represents only the three previously rated pilot cases (LLM-assigned ratings, not independent human assessments). No new scores are fabricated. `technical_reports.csv` preserves partial cases; `paired_technical_summary.csv` uses only matched trios. `selected_cases.csv` separates generated C from Critic approval. Raw clinical narrative, evidence and existing experiments remain local under `outputs/` (ignored by Git). Check the dataset's applicable access and redistribution conditions before sharing files externally.

## Qualitative review

`python -m evaluation.consolidate_offline` creates `outputs/final_review/` locally. It contains 21 reports in randomized order with new review IDs, the evidence and a separate architecture key, with the nine pilot ratings carried forward and twelve additional ratings left blank. Keep the key separate from reviewers. Existing review folders are never silently overwritten; use `--review-output` with a different unused directory for a fresh export. Pilot scores were previously assigned by ChatGPT; verify them and document reviewer provenance. No claim of independent, fully blinded clinical review is warranted. After completing scoring, use:

```powershell
python -m evaluation.score_abc outputs/final_review
```

The final score summary is generated locally. Until all remaining reviews are complete, do not report the pilot means as seven-case means. The scoring summary's generic description of manual scores does not establish human provenance; refer to the review notes and manifest.

## Offline functional scenarios

`python -m evaluation.run_offline_validation` executes eleven specified scenarios and exports actual pytest verdicts to `offline_scenarios.csv`. C1/C2 and H3 exercise actual deterministic guards. C3/C4 test that a *simulated* semantic finding prevents approval, not that GPT-5.5 can detect those errors. H1/H2 use scripted revised text and simulated semantic feedback; these verify the review workflow rather than improvement in human comprehension. C5/H4/H5/H6 verify orchestration and persistence with simulated agent responses. The saved real human sessions are distinct: seven sessions, one approval, no completed human-driven revision. The saved live Critic history remains separate. These checks do not establish clinical validity or real model reasoning performance.

## Validation performed on the uploaded snapshot

- 522 tests passed (9 additional collected tests compared with 513).
- 11/11 named controlled scenarios passed (seven new parameterized scenario cases plus four existing regression tests).
- Statement coverage: 91% for the previously used scope (agents, orchestration, scripts, ml_model and the three original A/B/C evaluation modules); 83% for the broader scope including all evaluation modules and new scripts. These denominators are different, so do not interpret the percentages as a regression of the original architecture. Standalone evaluation scripts were also executed against the real saved artifacts, outside the coverage run.
- No real IAedu requests, no new model training on the original dataset, no modification to archived runs. Tests were executed with dummy credentials in an isolated Linux environment; confirm locally before merge.

## Git hygiene

The archived Git index shows that `.env`, `.coverage` and `outputs/` are not currently tracked; it does not prove that secrets never appeared in earlier commits. The full source ZIP itself contains `.env`, `.git`, caches and raw outputs, so do not distribute it as-is. Do not add credentials, `.coverage`, cache folders, or raw experiment outputs. Keep trained model/data artifacts and existing evaluation results unchanged unless the team explicitly decides otherwise. Do not use blanket `git clean` or delete failed experiments. Preserve a local backup of the complete `outputs/abc_experiments/` and `outputs/patients/` directories for reproducibility. If real credentials were shared beyond authorized users, rotate them. Review staged changes before merging.

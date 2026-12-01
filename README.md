# Human-Centered Multi-Agent System for Explainable ICU Mortality Risk Assessment

Academic project developed in the context of Human-Centered Artificial Intelligence (HCAI / IACH).

## 1. Overview

This research prototype estimates ICU mortality risk using clinical information from the first 24 hours of admission and generates structured explanations of the prediction. It integrates an XGBoost model, TreeSHAP feature attribution, specialized Large Language Model (LLM) agents, automated quality verification, and explicit human review.

The system is designed to support the interpretation of model outputs, not to establish diagnoses, recommend treatments, or replace clinical judgment. Neither model predictions nor approved reports are clinically validated.

## 2. System architecture

```mermaid
flowchart TD
    D[eICU clinical data] --> V[Vital Signs Agent]
    D --> L[Laboratory Agent]
    D --> K[Clinical Agent]
    D --> F[53 predictive features]
    F --> X[XGBoost and TreeSHAP]
    V --> S[Severity Agent]
    L --> S
    K --> S
    X --> S
    P[APACHE IV / IVa references] --> S
    S --> E[Explanation Agent]
    E --> C[Critic Agent]
    C -->|Revision required, within limit| E
    C --> R[Human review interface]
    R -->|Feedback and revision| E
    R -->|Explicit human approval and Critic approval| A[Approved research report]
```

| Component | Responsibility |
| --- | --- |
| Vital Signs Agent | Processes heart rate, respiratory rate, oxygen saturation and blood pressure; selects evidence-supported observations. |
| Laboratory Agent | Processes BUN, creatinine, glucose, sodium and potassium, including descriptive temporal patterns. |
| Clinical Agent | Selects documented demographic, admission, diagnostic and medical-history information. |
| Severity Agent | Integrates clinical findings, the independent XGBoost prediction, SHAP contributions and available APACHE reference estimates. |
| Explanation Agent | Produces a structured mortality summary, clinical summary, SHAP summary, overall explanation and limitations. |
| Critic Agent | Combines deterministic checks and LLM-based semantic assessment; returns structured revision feedback when necessary. |
| Single-Agent | Experimental baseline receiving deterministic clinical evidence and the same numerical prediction evidence, without specialized LLM selections. |
| Orchestrator | Coordinates execution, validation, persistence, error handling and automatic revision cycles. |
| Human Review / CLI | Provides evidence inspection, feedback, revision history and explicit approval. |

The mortality probability is calculated by XGBoost independently of LLM-generated findings. SHAP contributions are expressed in log-odds and describe model behavior, not causal relationships or direct percentage-point changes in risk. Missing and imputed measurements are distinguished. APACHE estimates are descriptive references, not model inputs or proof of prediction validity. Clinical reference-range classifications remain disabled pending appropriate validation.

The automatic Critic loop allows up to two revisions after the initial explanation by default. An unapproved report must not be treated as approved merely because the revision limit has been reached. Human feedback is treated as a revision request, not as new clinical evidence.

## 3. Repository structure

```text
.
├── agents/                  # Specialized, severity, explanation, critic and baseline agents
├── orchestration/           # Pipeline coordination and human review
├── ml_model/
│   ├── prepare_data.py       # Predictive feature preparation
│   ├── train_model.py        # Patient-level split and XGBoost training
│   ├── predict.py            # Prediction and SHAP attribution
│   ├── evaluate_model.py     # Predictive performance evaluation
│   ├── models/              # Trained model artifact
│   └── results/             # Split, metrics and calibration outputs
├── evaluation/              # Technical, qualitative and offline evaluation scripts
│   └── results/             # Evaluation tables, summaries and figures
├── scripts/                 # Interactive CLI and live Critic experiment
├── tests/                   # Automated regression and functional tests
├── fixtures/                # Test fixtures
├── processed_data/           # Prepared clinical data (required for live analysis)
├── data/                     # Local eICU source data (ignored by Git)
├── notebooks/                # Local exploratory/data preparation notebooks, if available
├── outputs/                  # Local patient sessions and experimental artifacts (ignored by Git)
├── .env.example             # Environment variable template
├── requirements.txt         # Python dependencies
├── README_ABC.md             # Supplementary A/B/C evaluation documentation
└── README_FINAL.md           # Supplementary offline validation and consolidation notes
```

Some paths are local artifacts, not necessarily included in a Git clone. See Section 5 before running the application or reproducing saved experiments.

## 4. Installation and configuration

### Requirements

- Python 3.13 (the final Windows validation used Python 3.13.2).
- Git, if cloning the repository.
- Access to the required eICU demo data and trained model artifacts for patient analysis.
- An authorized IAedu API endpoint, channel and key for live LLM requests only.

From the repository root, create a virtual environment and install dependencies:

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Dependencies include NumPy, pandas, scikit-learn, XGBoost, SciPy, joblib, Matplotlib, SHAP, Pydantic v2, requests, python-dotenv, pytest and pytest-cov. The current requirements file does not pin all package versions; exact dependency reproducibility across environments is therefore not guaranteed. Use the original environment when loading saved model artifacts if compatibility issues arise.

### IAedu configuration

Copy the template into a local `.env` file if one does not already exist:

```powershell
Copy-Item .env.example .env
```

On Linux/macOS, use `cp .env.example .env` instead. Fill in the values supplied by the authorized service administrator:

```dotenv
IAEDU_API_ENDPOINT=
IAEDU_CHANNEL_ID=
IAEDU_API_KEY=
```

The project experiments used GPT-5.5 through IAedu. Confirm that the configured channel points to the intended model before reproducing live experiments. Never commit or distribute the populated `.env` file. No real API credentials are required for the controlled offline scenario runner; if a module requires configuration during test imports, use non-secret dummy values in a local test environment. Do not execute live commands with dummy configuration.

## 5. Data and required artifacts

The project uses the eICU Collaborative Research Database Demo v2.0.1. Obtain data through the official PhysioNet dataset page: https://physionet.org/content/eicu-crd-demo/2.0.1/ . Follow the applicable access, attribution and redistribution conditions.

The original demo contains 2,520 ICU stays. The predictive cohort contains 1,626 eligible stays from 1,332 patients, including 79 mortality events. Eligibility requires a stay longer than 24 hours and a known ICU discharge outcome. The patient-level test split contains 331 stays and 16 mortality events.

For normal inference, verify that the following artifacts are available at their expected paths:

```text
data/apachePatientResult.csv
processed_data/vital_agent_data.csv
processed_data/lab_agent_data.csv
processed_data/lab_agent_raw.csv
processed_data/clinical_agent_data.csv
ml_model/ml_features_24h.csv
ml_model/models/xgboost_24h.joblib
```

For reproducing model preparation, also provide `data/patient.csv.gz` or `data/patient.csv`, `processed_data/vitalPeriodic_agent_raw.csv` and `processed_data/vitalAperiodic_agent_raw.csv`, together with the clinical and laboratory processed files above. For model evaluation, retain `ml_model/results/split_24h.json`.

The preparation notebooks are complementary local research artifacts; they are not a single automated raw-to-processed ETL entry point. The existing model preparation script consumes the prepared intermediate tables. If these are absent, recover them from the authorized project archive or reproduce them using the corresponding notebooks and source data. Do not assume a clean clone includes ignored data, notebooks or saved outputs.

Only load trusted model artifacts. The joblib format is not safe for untrusted files.

## 6. Running the application

Run all commands from the repository root.

### Interactive application (live API for new analysis or revisions)

```powershell
python -m scripts.start_iach
```

Or provide an ICU stay identifier directly:

```powershell
python -m scripts.start_iach 141765
```

To start a new analysis explicitly, or reopen a saved analysis:

```powershell
python -m scripts.start_iach 141765 --rerun
python -m scripts.start_iach 141765 --resume
```

Resuming a saved session does not regenerate the original report. Requesting a new revision from that session does require live LLM calls. A saved session must already exist for `--resume` to work. Use `--reviewer <identifier>` to identify the reviewer and `--verbose` for detailed pipeline messages.

The review menu provides:

| Option | Action |
| --- | --- |
| 1 | Approve the report (requires Critic approval and explicit confirmation). |
| 2 | Request a revision using textual feedback. |
| 3 | View the full structured report. |
| 4 | View version and decision history. |
| 5 | View technical prediction, APACHE and SHAP details. |
| 6 | View a more accessible explanation. |
| 7 | Exit and preserve the session. |

Saved patient artifacts and review histories are stored under `outputs/patients/<patient_id>/`. Human approval records acceptance of a research report; it is not clinical approval.

## 7. Predictive model and explainability

The model uses 53 original features: 24 vital-sign summaries, 25 laboratory summaries and four clinical/demographic features. Numerical missing values are median-imputed, categorical missing values use the most frequent category, and categorical features are one-hot encoded. Preprocessing is fitted on training data only.

The model was evaluated using a patient-level train/test split, training-set cross-validation and patient-level bootstrap confidence intervals.

### Reproduce the predictive pipeline (optional)

The trained model and original results should be reused for reproducing the reported experiment. The following commands regenerate artifacts and may overwrite existing model files, splits and results. Back up the original artifacts or use a separate working copy before running them.

```powershell
python -m ml_model.prepare_data
python -m ml_model.train_model
python -m ml_model.evaluate_model
python -m evaluation.check_split
python -m evaluation.evaluate_shap
python -m evaluation.verify_shap
```

These commands do not call the IAedu API. Model preparation requires the source and processed data described in Section 5. Training is not required for normal inference when the saved model is available.

Key saved results include:

- `ml_model/results/evaluation_24h.json`, `training_24h.json`, `split_24h.json` and `threshold_grid_24h.csv`;
- `ml_model/results/calibration_bins_24h.csv` and `calibration_24h.png`;
- `evaluation/results/shap_feature_importance_24h.csv`, `shap_global_24h.png`, `shap_waterfall_24h.png`, `shap_local_24h.json` and `shap_verification_24h.json`.

## 8. Experimental configurations (A/B/C)

| Configuration | Description |
| --- | --- |
| A — Single-Agent | One LLM-based baseline receives deterministic clinical evidence and prediction information. |
| B — Multi-Agent | Specialized agents contribute to an initial explanation before Critic review. |
| C — Multi-Agent + Critic | The same initial B explanation is reviewed and, if necessary, revised by the Critic workflow. |

The configurations share numerical XGBoost, SHAP and APACHE evidence. A sees deterministic candidate evidence rather than the specialized agents' LLM-selected findings. B is saved before Critic review; C is the final reviewed version, even if not approved. This permits a paired comparison and separates Critic approval from narrative quality.

### Offline input check

```powershell
python -m agents.single_agent.single_agent 141765 --offline-test
```

This validates the baseline input without calling the API or saving a new result. It requires the prepared clinical data and existing severity output for the selected episode.

### Generate reports (optional; real IAedu requests)

```powershell
python -m evaluation.run_abc --patient-ids 141765 1694608 176730 --max-revisions 2 --confirm-live-test
```

Each invocation creates a separate directory under `outputs/abc_experiments/`. Do not execute this command merely to inspect existing results. The service returned repeated rate-limit errors (429) during expansion, so additional live runs are not required for the completed exploratory analysis. The exact upstream quota mechanism is unknown. If rate limits recur, stop issuing requests and preserve the partial run rather than repeatedly launching batches.

The experiment directory includes a manifest of attempted cases, patient reports and revision histories, technical audit CSV files, review reports, clinical/model evidence, a review key, and a scoring grid. Some files are only generated when relevant reports are available. The approved-trio audit excludes unapproved C reports; use the manifest and all-available audit to retain the correct denominators.

## 9. Reproducing the saved experimental analysis (offline)

The following commands operate on existing artifacts and do not require new IAedu requests. A plain Git clone may contain aggregate results but not the ignored `outputs/` directories needed to reproduce them. Restore the authorized experimental archive locally first.

### Consolidate selected runs

```powershell
python -m evaluation.consolidate_offline
```

The default selected runs are:

- Pilot: `20261201T122928Z_1b38da41`.
- Final expansion attempt: `20261201T131152Z_8774f97e`.

Selection was made retrospectively at run level, not based on individual report quality. Earlier attempts are retained separately. The consolidation preserves incomplete cases and includes unapproved C narratives in matched comparisons. It generates tables and figures in `evaluation/results/final_offline/` and a review folder at `outputs/final_review/`. Existing review folders are not silently overwritten. Use `--review-output` with a new directory if a fresh export is required; retain the completed scoring files separately.

### Qualitative assessment

Review each report against the associated evidence using the following exploratory rubric:

| Criterion | What is assessed |
| --- | --- |
| Factual consistency | Agreement with recorded clinical facts. |
| SHAP alignment | Correct interpretation of feature direction, units and model behavior. |
| Completeness | Coverage of relevant observations, contributions and limitations. |
| Clarity | Readability and organization. |
| Evidence grounding | Support for claims and appropriate treatment of uncertainty. |

Score each criterion as 0 (insufficient), 1 (partial) or 2 (good), for a maximum of 10 points per report. Record justifications. Keep `review_key.csv` separate from reviewers where possible. Do not assign zero to missing reports or missing ratings.

After completing `manual_abc_evaluation.csv`, compute the summary:

```powershell
python -m evaluation.score_abc outputs/final_review
```

The folder must also contain the matching `review_key.csv` and `manifest.json`. The script aggregates existing ratings; it does not judge report text or generate ratings. The final qualitative package must be added separately if not already present. Preserve the final graphs and paired score table in `evaluation/results/final_offline/`.

The current qualitative ratings were assigned by ChatGPT (LLM-based exploratory assessment), not by independent clinicians. The team should verify them and document reviewer provenance before submission. The review was not fully blinded. Do not interpret these scores as clinical validation or proof of general superiority.

### Additional technical audit

```powershell
python -m evaluation.evaluate_agents
```

This audits saved standard patient outputs and regenerates `agents_review.csv` and `agents_audit.json`. It is separate from the paired experimental audit; back up any manually completed fields before rerunning it.

## 10. Critic and human-in-the-loop validation

### Controlled offline scenarios

```powershell
python -m evaluation.run_offline_validation
```

The runner executes eleven named scenarios and saves actual pytest verdicts in `evaluation/results/final_offline/offline_scenarios.csv`. The scenarios cover incorrect mortality, imputation disclosure, simulated SHAP causal and APACHE superiority findings, revision limits, simulated simplification and clarification feedback, incorrect human feedback, failed revision recovery, explicit approval and version history.

Some scenarios exercise actual deterministic guards; others use scripted responses or simulated semantic findings. These tests validate software behavior, not the semantic detection ability of the real GPT-5.5 model or actual user comprehension.

### Optional controlled live Critic experiment

```powershell
python -m scripts.live_feedback_loop_test --patient-id 156906 --max-revisions 2 --confirm-live-test
```

This is the implemented error-injection protocol requiring real IAedu calls. It is not necessary to reproduce the offline validation, and no completed live error-injection result is claimed here. The naturally occurring live Critic revision history is separate evidence.

## 11. Automated tests

Run the complete test suite:

```powershell
python -m pytest -q
```

To reproduce the broad coverage measurement:

```powershell
python -m pytest --cov=agents --cov=orchestration --cov=scripts --cov=ml_model --cov=evaluation --cov-report=term-missing
```

The final local Windows validation reported 522 passing tests, no failures and 83% statement coverage (3,916 statements, 673 not covered). The eleven named offline scenarios also passed; they are a selection from the test suite, not eleven additional independent tests. Coverage includes evaluation scripts that may be exercised separately outside pytest. It does not establish clinical correctness or production readiness.

## 12. Summary of available results

| Predictive metric | Result | 95% bootstrap CI |
| --- | ---: | --- |
| ROC-AUC | 0.7133 | 0.5857–0.8400 |
| Average Precision | 0.1843 | 0.0636–0.3741 |
| Brier Score | 0.0441 | 0.0254–0.0652 |

At the experimental threshold of 0.03, test sensitivity was 62.5% and precision was 7.46%. The model is exploratory and the small number of mortality events limits the precision of performance estimates.

| Experimental outcome | Result |
| --- | ---: |
| Intended ICU stays | 15 |
| Available A/B/C reports | 24/45 |
| Complete paired episodes | 7/15 |
| Reports in paired comparison | 21 |
| Critic-approved reports among paired C cases | 6/7 |
| Controlled offline scenarios passed | 11/11 |
| Saved human review sessions | 7 |
| Saved explicit human approvals | 1 |
| Saved completed real human-driven revisions | 0 |

The final LLM-based qualitative analysis of the seven matched episodes yielded mean totals of 8.71/10 (A), 7.43/10 (B) and 7.86/10 (C). These values refer to the separately supplied completed qualitative evaluation package; verify its presence and the team's review before treating them as submission-ready results. The pilot-only graph and summary represent three episodes and must not be mistaken for the final seven-case results.

## 13. Limitations and future work

- The demo dataset is small and imbalanced; the model applies only to eligible stays extending beyond the first 24 hours.
- API rate-limit errors prevented completion of the planned A/B/C sample. The matched subset may not be representative.
- The qualitative evaluation is exploratory, LLM-based and not independently clinically validated.
- Critic approval is not proof of factual or clinical correctness. Revisions may introduce new issues.
- The controlled offline scenarios do not replace live semantic assessment or usability studies with healthcare professionals.
- The real human review records demonstrate saved sessions and approval, but not a completed human-driven revision cycle.
- Future work includes larger paired experiments, independent reviewers, clinical usability studies, further calibration assessment, and a shared API client with explicit rate-limit handling and resumable experiments.

## 14. Repository hygiene and reproducibility

Never commit API keys, `.env`, `.coverage`, virtual environments, caches or raw local experimental outputs. Use `.env.example` for configuration documentation. Preserve authorized backups of raw runs (including failures), review evidence, trained models, patient splits and completed evaluation grids. Follow applicable data redistribution conditions before sharing clinical artifacts or generated narratives.

The repository's `.gitignore` excludes `data/`, `outputs/`, `notebooks/` and several local files. A clean Git archive therefore differs from a local working directory. Aggregate evaluation results may be shared through the repository where permitted; raw results required to reproduce them must be available separately to authorized users.

For a final submission, review the staged file list with `git status --short` and `git diff --cached --stat`. Do not delete the original experimental history or overwrite the reported model merely to reproduce figures.

## 15. References and acknowledgements

- Pollard et al. (2018). *The eICU Collaborative Research Database, a freely available multi-center database for critical care research*. Scientific Data. https://doi.org/10.1038/sdata.2018.178
- eICU Collaborative Research Database Demo v2.0.1: https://physionet.org/content/eicu-crd-demo/2.0.1/
- XGBoost documentation: https://xgboost.readthedocs.io/
- SHAP documentation: https://shap.readthedocs.io/

See the accompanying academic report for the full literature review and methodology. See `LICENSE.txt` and the original dataset terms for applicable data licensing information; do not assume that the dataset license also licenses all project source code.

# COM774 CW2 – Vulnerability Exploitation Prediction: MLOps Pipeline

Kavya Gosala · B01054993 · COM774 Intelligence Engineering and Infrastructure

Predicts whether a CVE will be exploited (`is_exploited`) so that patch teams can rank
remediation work. Builds on the CW1 data pipeline (`v2_clean`).

## Structure

```
config.yaml                 all paths, thresholds and gate limits (one place to change)
src/prep.py                 fixes found in the CW1 output (duplicates, CRIT/CRITICAL, constant column)
src/train.py                trains one iteration, time-based split, logs to MLflow
src/drift.py                KS test + PSI per feature; exit 1 = retrain
src/simulate_drift.py       builds a clearly labelled SIMULATED shifted batch for the demo
src/score.py                Azure ML online endpoint scoring script (init/run)
src/promote.py              governance: audit log + new production baseline
tests/test_data_contract.py data tests (before training)
tests/test_model_gate.py    quality gate: beats chance, PR-AUC lift, no regression, latency
tests/test_scoring.py       API contract tests
tests/locustfile.py         load test against the live endpoint
azure/*.yml                 data asset, environment, training job, endpoint, blue deployment
.github/workflows/mlops.yml CI/CD: prep -> data tests -> train -> gate -> approval -> deploy -> smoke test
```

## Run locally

```bash
pip install -r requirements.txt
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db   # or the Azure ML workspace URI
python src/prep.py
python src/train.py --model logreg               # iteration 1
python src/train.py --model hgb                  # iteration 2
pytest tests -v
python src/simulate_drift.py
python src/drift.py --reference outputs/reference.csv --current data/simulated_drift_batch.csv
mlflow ui                                        # compare runs side by side
```

## Run on Azure ML (the module's platform)

```bash
az login
az extension add -n ml
az configure --defaults group=<resource-group> workspace=<workspace>
az ml data create -f azure/data-asset.yml
az ml environment create -f azure/environment.yml
az ml compute create -n cpu-cluster --type amlcompute --size Standard_DS11_v2 --min-instances 0 --max-instances 1
az ml job create -f azure/train-job.yml --set inputs.model=logreg      # iteration 1
az ml job create -f azure/train-job.yml --set inputs.model=hgb         # iteration 2
# register the chosen job's output as vuln-exploit-model, then:
az ml online-endpoint create -f azure/endpoint.yml
az ml online-deployment create -f azure/deployment.yml --all-traffic
az ml online-endpoint invoke -n vuln-exploit-endpoint --request-file tests/sample_request.json
```

**Cost control:** the compute cluster scales to 0 nodes. **Delete the endpoint straight after
recording** (`az ml online-endpoint delete -n vuln-exploit-endpoint --yes`) because managed
endpoints are billed for every hour they exist.

## GitHub Actions secrets

`AZURE_CREDENTIALS` (service principal JSON), `AZURE_RESOURCE_GROUP`, `AZURE_ML_WORKSPACE`.
Create a GitHub environment named `production` with yourself as required reviewer to get
the manual approval step (governance).

## Data versions

| Version | Source | Rows | Exploited | Config |
|---|---|---|---|---|
| v2 | CW1 output file (`vulnerability_data_clean.csv`) | 25,032 -> 24,335 after dedup | 3.9% | `config_v2.yaml` |
| v3 | NVD 2022-2026 + CISA KEV catalogue (rebuilt with `src/build_v3.py`) | 243,502 | 895 (0.37%) | `config.yaml` |

v3 sources: CISA KEV from github.com/cisagov/kev-data; NVD yearly feeds from the
github.com/fkie-cad/nvd-json-data-feeds mirror (downloaded 8 Dec 2026).
EPSS was deliberately excluded: it is itself an exploitation model, so using it to predict
KEV listing is near-circular. CISA KEV/SSVC fields, reference tags and NVD analysis status
are excluded as post-exploitation leakage.

## Results (all real runs)

| Run | Data | Model | Train / test | ROC-AUC | PR-AUC (lift) | Recall @ top 10% | Gate |
|---|---|---|---|---|---|---|---|
| 1 | v2 | Logistic regression | <=2025 / 2026 | 0.484 | 0.040 (1.0x) | 0.10 | **Blocked** |
| 2 | v2 | HistGradientBoosting | <=2025 / 2026 | 0.528 | 0.044 (1.1x) | 0.10 | **Blocked** |
| 3 | v3 | Logistic regression | <=2024 / 2025 | 0.881 | 0.052 (12x) | 0.63 | Pass |
| 4 | v3 | HistGradientBoosting | <=2024 / 2025 | **0.893** | **0.068 (16x)** | **0.66** | Pass -> deployed |
| - | v3 | Run 4 model, not retrained | <=2024 / 2026 H1 | 0.875 | 0.048 | 0.61 | (decay) |
| 5 | v3 | HistGradientBoosting retrained | <=2025 / 2026 H1 | **0.903** | **0.075 (23x)** | 0.65 | Pass, no regression -> promoted |

Drift check, 2026 production batch vs training reference: 15 features drifted (KS p<0.05 and PSI>0.2),
mainly far more CVEs without a CVSS score (PSI 0.43), changed vendor/assigner mix and
description length -> retraining triggered.

Test year 2025: 47,575 CVEs, 200 exploited. 2026 H2 is held out from evaluation because recent
CVEs have had too little time to be added to KEV (label lag).

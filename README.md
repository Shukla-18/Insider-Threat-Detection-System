# AI-Powered Insider Threat Detection System

This repository contains a deployable prototype for insider-threat detection using CERT email behavior and psychometric context. It builds a hybrid risk score, saves explainable artifacts, and serves a multi-page cyber-themed web console.

## What This Project Includes

- `main.py`: runs the end-to-end pipeline
- `model.py`: data loading, feature engineering, model training, scoring, artifact generation
- `webapp/`: final evaluator-facing HTML/CSS/JS dashboard with a lightweight Python server
- `presentation/create_ppt.py`: generates the final presentation deck
- `docs/TEAM_GUIDE.md`: plain-language explanation for your team
- `docs/PRESENTATION_NOTES.md`: speaking script for the demo

## Final Product Scope

This build currently focuses on the email-monitoring phase of insider-threat detection because the working dataset uses:

- `email.csv`
- `psychometric.csv`

The same architecture can later be extended to logon, device, file, and web activity without changing the overall product flow.

## Tech Stack

- Python
- Pandas and NumPy
- scikit-learn
- KaggleHub
- HTML, CSS, JavaScript
- Python `http.server` backend
- python-pptx

## Project Flow

1. Load CERT email activity and psychometric context
2. Aggregate behavior by `user + day`
3. Engineer suspicious-behavior features
4. Score risk with `RandomForestClassifier + IsolationForest + rule signals`
5. Save artifacts and email-level evidence
6. Serve the cyber console locally

## Key Features

- Hybrid insider-risk detection
- Imbalanced-data-friendly evaluation metrics
- Separate `Email Evidence` page with exact reasons behind suspicious emails
- Multi-page cyber console:
  - Overview
  - Alerts
  - Email Evidence
  - Analytics
  - Pipeline
- PowerPoint generator and presentation notes

## Setup

Install dependencies:

```powershell
& 'C:\Users\Pratham shukla\AppData\Local\Programs\Python\Python312\python.exe' -m pip install -r .\requirements.txt
```

## Run With KaggleHub

Set the environment variables:

```powershell
$env:DATA_SOURCE='kagglehub'
$env:KAGGLE_DATASET_SLUG='nitishabharathi/cert-insider-threat'
$env:KAGGLE_EMAIL_FILE='email.csv'
$env:KAGGLE_PSYCHOMETRIC_FILE='psychometric.csv'
$env:MAX_EMAIL_ROWS='150000'
```

Build artifacts:

```powershell
& 'C:\Users\Pratham shukla\AppData\Local\Programs\Python\Python312\python.exe' .\main.py
```

Start the final web console:

```powershell
& 'C:\Users\Pratham shukla\AppData\Local\Programs\Python\Python312\python.exe' .\webapp\server.py
```

Open:

```text
http://127.0.0.1:8000
```

## Run With Local CSV Files

If you already have local CERT files available in the expected paths, run:

```powershell
& 'C:\Users\Pratham shukla\AppData\Local\Programs\Python\Python312\python.exe' .\main.py
& 'C:\Users\Pratham shukla\AppData\Local\Programs\Python\Python312\python.exe' .\webapp\server.py
```

## Generate The PPT

```powershell
& 'C:\Users\Pratham shukla\AppData\Local\Programs\Python\Python312\python.exe' .\presentation\create_ppt.py
```

The generated `.pptx` is intentionally excluded from Git and can be created locally any time.

## Model Summary

- Aggregation unit: `user + day`
- Supervised model: `RandomForestClassifier`
- Unsupervised model: `IsolationForest`
- Explainable rules:
  - off-hours email activity
  - weekend activity
  - external outreach spike
  - attachment burst
  - large outbound transfer
  - multi-recipient broadcast behavior
  - elevated psychometric risk

Final risk score:

- `50%` Random Forest
- `35%` Isolation Forest
- `15%` rule-based signals

## Metrics

Because insider-threat data is imbalanced, the main evaluation metrics are:

- Macro Precision
- Macro Recall
- Macro F1
- Balanced Accuracy

Raw accuracy is kept secondary.

## GitHub Upload Notes

This repo is cleaned for submission. The following are intentionally excluded from Git:

- virtual environment files
- cached Python files
- generated artifacts
- generated PPT exports
- local-only archived files

That keeps the GitHub upload focused on evaluator-relevant code, docs, and the final web console.

## Presentation Note

If judges ask about labels, say this clearly:

`This is a working email-focused insider-threat prototype built on the currently available CERT dataset scope, with proxy evaluation until full answer labels and additional log sources are integrated.`

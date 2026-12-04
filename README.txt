# PCA Behaviour Prediction Demo

A beginner-friendly Flask dashboard for demonstrating PCA + Logistic Regression on a synthetic student-behaviour dataset.

## Run on Windows

1. Install Python 3.10 or newer.
2. Extract this ZIP.
3. Open Command Prompt inside the extracted `pca_behaviour_demo` folder.
4. Run:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

5. Open `http://127.0.0.1:5000` in your browser.

## Demo sequence

1. Show the dashboard: 600 synthetic records and 7 input features.
2. Explain the pipeline: StandardScaler -> PCA (retain 90% variance) -> Logistic Regression.
3. Scroll to the explained-variance chart and confusion matrix.
4. Enter or change the seven sample values and click **Run prediction**.
5. Click **Download CSV** to show the generated dataset.

## Important note

This is a reproducible classroom demo with its own synthetic-data generation rule. Its measured accuracy is calculated when the app starts and may differ from the 59.3% shown in the supplied presentation. Do not claim it reproduces the PPT's exact 59.3% unless the original dataset-generation script is used and the result is verified. The labels are illustrative only, not a validated measure of student behaviour. Never use this demo to judge real students.

from flask import Flask, render_template, request, jsonify, Response
import numpy as np
import pandas as pd
import io
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

app = Flask(__name__)

FEATURES = [
    "Study hours/day", "Attendance (%)", "Screen time (hours)",
    "Sleep hours", "Assignment completion (%)",
    "Social activity (hours)", "Stress score"
]
CLASSES = ["Needs Support", "Moderate Engagement", "High Engagement"]

def build_project():
    # Deterministic, synthetic classroom dataset. No real student data is used.
    rng = np.random.default_rng(42)
    n = 600
    study = np.clip(rng.normal(4.5, 1.8, n), 0, 10)
    attendance = np.clip(rng.normal(76, 15, n), 25, 100)
    screen = np.clip(rng.normal(4.5, 1.8, n), 0.5, 11)
    sleep = np.clip(rng.normal(7, 1.2, n), 3, 10)
    assignments = np.clip(rng.normal(72, 20, n), 0, 100)
    social = np.clip(rng.normal(2.5, 1.2, n), 0, 7)
    stress = np.clip(rng.normal(5, 2, n), 0, 10)

    df = pd.DataFrame({
        FEATURES[0]: study, FEATURES[1]: attendance, FEATURES[2]: screen,
        FEATURES[3]: sleep, FEATURES[4]: assignments,
        FEATURES[5]: social, FEATURES[6]: stress
    }).round(2)

    # Illustrative engagement score with noise; labels are not a real assessment.
    score = (
        0.28 * (study / 10) +
        0.24 * (attendance / 100) +
        0.22 * (assignments / 100) +
        0.12 * (sleep / 10) -
        0.08 * (screen / 11) -
        0.06 * (stress / 10) +
        rng.normal(0, 0.16, n)
    )
    low, high = np.quantile(score, [1/3, 2/3])
    y = np.where(score <= low, CLASSES[0],
        np.where(score <= high, CLASSES[1], CLASSES[2]))

    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.25, random_state=42, stratify=y
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.90, svd_solver="full")),
        ("classifier", LogisticRegression(max_iter=2000))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    pca = model.named_steps["pca"]
    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions, labels=CLASSES)
    report = classification_report(
        y_test, predictions, labels=CLASSES, output_dict=True, zero_division=0
    )
    return df, model, accuracy, cm, pca, report, len(X_train), len(X_test)

df, model, accuracy, cm, pca, report, train_n, test_n = build_project()

@app.route("/")
def home():
    return render_template(
        "index.html",
        features=FEATURES,
        rows=df.head(8).to_dict(orient="records"),
        accuracy=round(accuracy * 100, 1),
        components=pca.n_components_,
        variance=round(float(pca.explained_variance_ratio_.sum()) * 100, 1),
        train_n=train_n,
        test_n=test_n,
        classes=CLASSES,
        matrix=cm.tolist(),
        variance_list=[round(float(x) * 100, 2) for x in pca.explained_variance_ratio_]
    )

@app.route("/predict", methods=["POST"])
def predict():
    try:
        values = [float(request.form[f"f{i}"]) for i in range(7)]
        if not (0 <= values[0] <= 24 and 0 <= values[1] <= 100 and
                0 <= values[2] <= 24 and 0 <= values[3] <= 24 and
                0 <= values[4] <= 100 and 0 <= values[5] <= 24 and
                0 <= values[6] <= 10):
            return jsonify({"error": "Please check the input ranges."}), 400
        sample = pd.DataFrame([values], columns=FEATURES)
        predicted = model.predict(sample)[0]
        probabilities = model.predict_proba(sample)[0]
        confidence = {str(c): round(float(p) * 100, 1)
                      for c, p in zip(model.classes_, probabilities)}
        return jsonify({"prediction": str(predicted), "probabilities": confidence})
    except (ValueError, KeyError):
        return jsonify({"error": "Enter a valid number in every field."}), 400

@app.route("/download")
def download():
    csv = df.to_csv(index=False)
    return Response(
        csv, mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=pca_behaviour_sample_dataset.csv"}
    )

if __name__ == "__main__":
    app.run(debug=True)

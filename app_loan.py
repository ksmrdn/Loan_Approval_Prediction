"""Loan approval checker (v2).

Serves the logistic-regression pipeline trained in loan_analysis_v2.ipynb.
Run:  python app_loan.py   then open http://127.0.0.1:3000
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, redirect, render_template, request, url_for

BASE = Path(__file__).resolve().parent
ARTIFACT = joblib.load(BASE / "models" / "loan_model_v2.joblib")
PIPELINE = ARTIFACT["pipeline"]
RESULTS = json.loads((BASE / "analysis" / "results_v2.json").read_text())

app = Flask(__name__)

CHOICES = {
    "Married": [("Yes", "Married"), ("No", "Not married")],
    "Dependents": [("0", "0"), ("1", "1"), ("2", "2"), ("3+", "3 or more")],
    "Education": [("Graduate", "Graduate"), ("Not Graduate", "Not graduate")],
    "Credit_History": [("yes", "Yes, meets guidelines"), ("no", "No"), ("unknown", "Not recorded")],
    "Property_Area": [("Rural", "Rural"), ("Semiurban", "Semiurban"), ("Urban", "Urban")],
}
TERMS = [360, 180, 480, 300, 240, 120, 84, 60, 36, 12]

# Readable names for the model's input columns
FACTOR_LABEL = {
    "Credit_History_cat": "Credit history",
    "Property_Area": "Property area",
    "Married": "Marital status",
    "Dependents": "Dependents",
    "Education": "Education",
    "Log_Total_Income": "Total monthly income",
    "LoanAmount": "Loan amount",
    "Loan_Amount_Term": "Loan term",
    "Loan_to_Income": "Loan-to-income ratio",
}


def _segment_rate(segment, key, value):
    for row in RESULTS["segments"][segment]:
        if str(row[key]) == value:
            return row
    return None


def _parse(form):
    """Validate the form. Returns (values, errors)."""
    values, errors = {}, {}
    for field, label, lo, hi in [
        ("ApplicantIncome", "Applicant income", 0, 1_000_000),
        ("CoapplicantIncome", "Co-applicant income", 0, 1_000_000),
        ("LoanAmount", "Loan amount", 1, 10_000),
    ]:
        raw = (form.get(field) or "").strip()
        try:
            v = float(raw)
            if not lo <= v <= hi:
                raise ValueError
            values[field] = v
        except ValueError:
            errors[field] = f"{label}: enter a number between {lo:,} and {hi:,}."
        values.setdefault(field, raw)
    if values.get("ApplicantIncome", 0) == 0 and values.get("CoapplicantIncome", 0) == 0 and not errors:
        errors["ApplicantIncome"] = "At least one income must be above 0."

    try:
        values["Loan_Amount_Term"] = int(form.get("Loan_Amount_Term", ""))
        if values["Loan_Amount_Term"] not in TERMS:
            raise ValueError
    except ValueError:
        errors["Loan_Amount_Term"] = "Choose a loan term."

    for field, options in CHOICES.items():
        v = form.get(field)
        if v not in {o[0] for o in options}:
            errors[field] = "Choose one option."
        values[field] = v
    return values, errors


def _features(v):
    total = v["ApplicantIncome"] + v["CoapplicantIncome"]
    return pd.DataFrame([{
        "Married": v["Married"],
        "Dependents": v["Dependents"],
        "Education": v["Education"],
        "Credit_History_cat": v["Credit_History"],
        "Property_Area": v["Property_Area"],
        "Log_Total_Income": float(np.log(total)),
        "LoanAmount": v["LoanAmount"],
        "Loan_Amount_Term": float(v["Loan_Amount_Term"]),
        "Loan_to_Income": v["LoanAmount"] / total,
    }]), total


def _factors(X):
    """Each input's push on the log-odds, compared with the average training applicant."""
    pre = PIPELINE.named_steps["pre"]
    clf = PIPELINE.named_steps["clf"]
    x = pre.transform(X)[0]
    x = np.asarray(x.todense()).ravel() if hasattr(x, "todense") else np.asarray(x).ravel()
    names = pre.get_feature_names_out()
    contrib = clf.coef_[0] * (x - ARTIFACT["train_mean"])
    grouped = {}
    for name, c in zip(names, contrib):
        col = name.split("__", 1)[1]
        source = next(s for s in FACTOR_LABEL if col == s or col.startswith(s + "_"))
        grouped[source] = grouped.get(source, 0.0) + float(c)
    rows = [{"label": FACTOR_LABEL[k], "value": round(val, 2)} for k, val in grouped.items()]
    rows.sort(key=lambda r: abs(r["value"]), reverse=True)
    top = rows[:4]
    scale = max(abs(r["value"]) for r in top) or 1.0
    for r in top:
        r["width"] = round(100 * abs(r["value"]) / scale)
    return top


@app.route("/", methods=["GET"])
def form():
    return render_template("form.html", choices=CHOICES, terms=TERMS, values={}, errors={})


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return redirect(url_for("form"))
    values, errors = _parse(request.form)
    if errors:
        return render_template("form.html", choices=CHOICES, terms=TERMS, values=values, errors=errors), 400

    X, total = _features(values)
    p = float(PIPELINE.predict_proba(X)[0, 1])
    ch = _segment_rate("credit_history", "Credit_History_cat", values["Credit_History"])
    holdout = RESULTS["holdout"]["Logistic regression"]
    labels = {k: dict(opts)[values[k]] for k, opts in CHOICES.items()}
    return render_template(
        "result.html",
        p=p,
        approved=p >= 0.5,
        factors=_factors(X),
        values=values,
        labels=labels,
        total=total,
        segment=ch,
        holdout=holdout,
        run_date=RESULTS["run_date"],
        rows=RESULTS["rows"],
    )


if __name__ == "__main__":
    app.run(debug=False, port=3000)

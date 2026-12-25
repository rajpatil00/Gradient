import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "gradient.pkl", "rb") as f:
    model = pickle.load(f)

# The target column in the notebook is "Online Classes Taken".
LABELS = {0: "No online classes", 1: "Takes online classes"}

# Dropdown fields: the numbers must match the encoding used during training.
CHOICES = {
    "Gender": ("Gender", [(0, "Female"), (1, "Male")]),
    "ParentalSupport": ("Parental support", [(0, "High"), (1, "Low"), (2, "Medium")]),
    "ExtracurricularActivities": ("Extracurricular activities", [(0, "0"), (1, "1"), (2, "2"), (3, "3")]),
}

# Number fields: (label, min, max, step, example)
NUMBERS = {
    "AttendanceRate": ("Attendance rate (%)", 0, 100, "any", 85),
    "Attendance (%)": ("Attendance (%)", 0, 100, "any", 75),
    "StudyHoursPerWeek": ("Study hours per week", 0, 100, "any", 18),
    "Study Hours": ("Study hours", 0, 24, "any", 2.5),
    "PreviousGrade": ("Previous grade", 0, 100, "any", 78),
    "FinalGrade": ("Final grade", 0, 100, "any", 80),
}

SECTIONS = [
    ("Student", ["Gender", "ParentalSupport", "ExtracurricularActivities"]),
    ("Attendance and study", ["AttendanceRate", "Attendance (%)", "StudyHoursPerWeek", "Study Hours"]),
    ("Grades", ["PreviousGrade", "FinalGrade"]),
]

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Online Class Predictor</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 32px 16px; min-height: 100vh; color: #1e1b4b;
         font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
         background: linear-gradient(135deg, #312e81, #6d28d9 55%, #db2777); }
  main { max-width: 760px; margin: auto; background: #fff; border-radius: 20px;
         overflow: hidden; box-shadow: 0 24px 60px rgba(0,0,0,.3); }
  header { padding: 28px 32px; background: #f5f3ff; border-bottom: 1px solid #e9e5ff; }
  h1 { margin: 0 0 6px; font-size: 1.7rem; }
  header p { margin: 0; color: #5b5780; }
  form { padding: 8px 32px 32px; }
  fieldset { border: 0; padding: 0; margin: 24px 0 0; }
  legend { font-weight: 700; color: #6d28d9; margin-bottom: 12px; }
  .grid { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); }
  label { display: block; font-size: .87rem; font-weight: 600; margin-bottom: 6px; }
  input, select { width: 100%; padding: 11px 12px; font: inherit; background: #fafaff;
                  border: 1.5px solid #dcd8f5; border-radius: 10px; }
  input:focus, select:focus { outline: 3px solid #c4b5fd; border-color: #7c3aed; }
  button { width: 100%; margin-top: 28px; padding: 14px; border: 0; border-radius: 12px;
           font: 700 1rem system-ui, sans-serif; color: #fff; cursor: pointer;
           background: linear-gradient(90deg, #6d28d9, #db2777); }
  button:hover { filter: brightness(1.1); }
  .result { margin: 24px 32px 0; padding: 20px; border-radius: 14px; text-align: center; }
  .good { background: #dcfce7; color: #14532d; }
  .bad { background: #fee2e2; color: #7f1d1d; }
  .result strong { display: block; font-size: 2rem; }
  .bar { height: 10px; margin-top: 12px; background: rgba(0,0,0,.1); border-radius: 9px; }
  .bar div { height: 100%; background: currentColor; border-radius: 9px; }
  @media (max-width: 520px) { header, form { padding-left: 20px; padding-right: 20px; }
                              .result { margin-left: 20px; margin-right: 20px; } }
</style>
</head>
<body>
<main>
  <header>
    <h1>Online Class Predictor</h1>
    <p>Enter the student's details to predict whether they take online classes.</p>
  </header>

  {% if error %}<div class="result bad" role="alert">{{ error }}</div>{% endif %}
  {% if result %}
  <div class="result {{ 'good' if result.cls == 1 else 'bad' }}" role="status">
    Prediction<strong>{{ result.label }}</strong>
    Model confidence: {{ result.confidence }}%
    <div class="bar"><div style="width: {{ result.confidence }}%"></div></div>
  </div>
  {% endif %}

  <form method="post">
    {% for title, names in sections %}
    <fieldset>
      <legend>{{ title }}</legend>
      <div class="grid">
      {% for name in names %}
        <div>
        {% if name in choices %}
          <label for="{{ name }}">{{ choices[name][0] }}</label>
          <select id="{{ name }}" name="{{ name }}">
            {% for value, text in choices[name][1] %}
            <option value="{{ value }}" {% if values.get(name) == value|string %}selected{% endif %}>{{ text }}</option>
            {% endfor %}
          </select>
        {% else %}
          {% set label, lo, hi, step, example = numbers[name] %}
          <label for="{{ name }}">{{ label }}</label>
          <input type="number" id="{{ name }}" name="{{ name }}" min="{{ lo }}" max="{{ hi }}"
                 step="{{ step }}" placeholder="e.g. {{ example }}" value="{{ values.get(name, '') }}" required>
        {% endif %}
        </div>
      {% endfor %}
      </div>
    </fieldset>
    {% endfor %}
    <button type="submit">Predict</button>
  </form>
</main>
</body>
</html>
"""


def read_form(form):
    """Validate the form and return one row in the model's column order."""
    row = {}
    for name in model.feature_names_in_:
        value = float(form[name])
        if name in CHOICES:
            valid = value in [v for v, _ in CHOICES[name][1]]
        else:
            _, lo, hi, _, _ = NUMBERS[name]
            valid = lo <= value <= hi
        if not valid:
            raise ValueError(name)
        row[name] = value
    return pd.DataFrame([row])


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    status = 200
    if request.method == "POST":
        try:
            data = read_form(request.form)
        except (KeyError, ValueError):
            error, status = "Please fill in every field with a value in range.", 400
        else:
            probs = model.predict_proba(data)[0]
            best = probs.argmax()
            cls = int(model.classes_[best])
            result = {"cls": cls, "label": LABELS[cls], "confidence": round(float(probs[best]) * 100, 1)}

    page = render_template_string(PAGE, sections=SECTIONS, choices=CHOICES, numbers=NUMBERS,
                                  values=request.form, result=result, error=error)
    return page, status


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))

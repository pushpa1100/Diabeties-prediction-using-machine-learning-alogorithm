from flask import Flask, request, render_template_string
import numpy as np
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# --------- TRAIN MODEL (simple demo model) ----------
# Sample training data (small version of diabetes data)
X = np.array([
    [2,120,70,20,79,25.0,0.35,31],
    [1,85,66,29,0,26.6,0.35,24],
    [8,183,64,0,0,23.3,0.67,32],
    [1,89,66,23,94,28.1,0.17,21],
    [0,137,40,35,168,43.1,2.29,33]
])

y = np.array([1,0,1,0,1])

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# --------- HTML + CSS ----------
HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Diabetes Prediction</title>
    <style>
        body {
            background:#f2f2f2;
            font-family: Arial;
        }
        .box {
            width:400px;
            background:white;
            padding:20px;
            margin:50px auto;
            border-radius:10px;
            box-shadow:0 0 10px gray;
            text-align:center;
        }
        input {
            width:95%;
            padding:10px;
            margin:6px;
        }
        button {
            background:#007bff;
            color:white;
            border:none;
            padding:10px;
            width:100%;
            border-radius:5px;
            cursor:pointer;
        }
        h2 { margin-top:15px; }
    </style>
</head>
<body>

<div class="box">
    <h1>Diabetes Prediction</h1>

    <form method="POST">
        <input name="p" placeholder="Pregnancies" required>
        <input name="g" placeholder="Glucose" required>
        <input name="bp" placeholder="Blood Pressure" required>
        <input name="s" placeholder="Skin Thickness" required>
        <input name="i" placeholder="Insulin" required>
        <input name="b" placeholder="BMI" required>
        <input name="d" placeholder="DPF" required>
        <input name="a" placeholder="Age" required>

        <button type="submit">Predict</button>
    </form>

    <h2>{{ result }}</h2>
</div>

</body>
</html>
"""

# --------- ROUTE ----------
@app.route("/", methods=["GET","POST"])
def home():
    result = ""
    if request.method == "POST":
        data = [
            float(request.form["p"]),
            float(request.form["g"]),
            float(request.form["bp"]),
            float(request.form["s"]),
            float(request.form["i"]),
            float(request.form["b"]),
            float(request.form["d"]),
            float(request.form["a"]),
        ]

        pred = model.predict([data])[0]

        if pred == 1:
            result = "⚠️ Likely Diabetic"
        else:
            result = "✅ Not Diabetic"

    return render_template_string(HTML, result=result)

# --------- RUN ----------
if __name__ == "__main__":
    app.run(debug=True)


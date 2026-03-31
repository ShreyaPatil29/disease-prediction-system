from flask import Flask, render_template, request
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# Load dataset
df = pd.read_csv("dataset.csv")

# Input and Output
X = df.iloc[:, :-2]
y = df["prognosis"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# 🔥 Precautions dictionary
precautions_dict = {
    "Fungal infection": "Keep area clean, use antifungal cream",
    "Allergy": "Avoid allergens, take antihistamines",
    "GERD": "Avoid spicy food, eat small meals",
    "Chronic cholestasis": "Healthy diet, avoid alcohol",
    "Drug Reaction": "Stop medication, consult doctor",
    "Peptic ulcer disease": "Avoid spicy food, reduce stress",
    "Diabetes": "Exercise regularly, control sugar intake",
    "Hypertension": "Reduce salt, exercise daily",
    "Migraine": "Avoid stress, proper sleep",
    "Common Cold": "Drink warm fluids, take rest"
}

# Home page
@app.route('/')
def home():
    return render_template("index.html", columns=X.columns)

# Prediction
@app.route('/predict', methods=['POST'])
def predict():
    input_data = []
    selected = False

    for col in X.columns:
        value = request.form.get(col)
        if value == "on":
            input_data.append(1)
            selected = True
        else:
            input_data.append(0)

    # If no symptom selected
    if not selected:
        return render_template("index.html",
                               prediction_text="Please select at least one symptom",
                               medicine="",
                               precautions="",
                               confidence="",
                               columns=X.columns)

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data], columns=X.columns)

    # Prediction
    prediction = model.predict(input_df)[0]

    # Confidence
    probabilities = model.predict_proba(input_df)
    confidence = round(max(probabilities[0]) * 100, 2)

    # Medicine
    medicine = df[df["prognosis"] == prediction]["medicine"].values[0]

    # Precautions
    precautions = precautions_dict.get(prediction, "Take rest and consult doctor")

    return render_template("index.html",
                           prediction_text=prediction,
                           medicine=medicine,
                           precautions=precautions,
                           confidence=confidence,
                           columns=X.columns)

# Run app
if __name__ == "__main__":
    app.run(debug=True)
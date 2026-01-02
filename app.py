from flask import Flask, request, render_template
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the trained model
model = pickle.load(open("LinearRegressionmodel.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    # Get data from form
    name = request.form['name']
    company = request.form['company']
    kms_driven = float(request.form['kms_driven'])
    fuel_type = request.form['fuel_type']
    year = int(request.form['year'])

    # Create dataframe for model
    input_df = pd.DataFrame({
        'name': [name],
        'company': [company],
        'kms_driven': [kms_driven],
        'fuel_type': [fuel_type],
        'year': [year]
    })

    # Predict using model
    prediction = model.predict(input_df)[0]
    prediction = round(prediction, 2)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)

from flask import Flask, request, render_template
import numpy as np
import pickle
import os

app = Flask(__name__)

# Load models
try:
    scaler = pickle.load(open("models/standardscaler.pkl", "rb"))
    model = pickle.load(open("models/modelforprediction.pkl", "rb"))
    print("Models loaded successfully")
except Exception as e:
    print(f"Error loading models: {e}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    try:
        print("Form data received:", request.form)
        data = [
            float(request.form['pregnancies']),
            float(request.form['glucose']),
            float(request.form['bloodpressure']),
            float(request.form['skinthickness']),
            float(request.form['insulin']),
            float(request.form['bmi']),
            float(request.form['diabetespedigreefunction']),
            float(request.form['age'])
        ]
        print("Input data:", data)
        scaled_data = scaler.transform([data])
        print("Scaled data:", scaled_data)
        result = model.predict(scaled_data)[0]
        print("Prediction result:", result)
        return render_template('result.html', result=int(result))
    except Exception as e:
        print("Error occurred:", str(e))
        return f"Error: {str(e)}"

if __name__ == '__main__':
    print("Starting Flask app...")
    app.run(host='127.0.0.1', port=5000, debug=True)


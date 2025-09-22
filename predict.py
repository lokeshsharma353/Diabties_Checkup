import pickle
import numpy as np

def predict_diabetes(pregnancies, glucose, bloodpressure, skinthickness, insulin, bmi, diabetespedigreefunction, age):
    scaler = pickle.load(open("models/standardscaler.pkl", "rb"))
    model = pickle.load(open("models/modelforprediction.pkl", "rb"))
    
    data = [pregnancies, glucose, bloodpressure, skinthickness, insulin, bmi, diabetespedigreefunction, age]
    scaled_data = scaler.transform([data])
    result = model.predict(scaled_data)[0]
    
    return int(result)

if __name__ == "__main__":
    # Test prediction
    result = predict_diabetes(6, 148, 72, 35, 0, 33.6, 0.627, 50)
    print(f"Prediction: {result}")
    print("1 = Diabetic, 0 = Not Diabetic")
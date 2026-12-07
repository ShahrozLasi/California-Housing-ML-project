import joblib
import pandas as pd

def predict_house_value(input_data):

    artifact = joblib.load('models/housing_model.joblib')

    model=artifact['model']
    
    feature_names=artifact['feature_names']

    input_df=pd.DataFrame([input_data], columns=feature_names)

    prediction=model.predict(input_df)

    return float(prediction[0])

if __name__ == "__main__":

    sample={
        'MedInc': 5.2,
        'HouseAge': 25,
        'AveRooms': 5.5,
        'AveBedrms': 1.1,
        'Population': 800,
        'AveOccup': 3.0,
        'Latitude': 34.05,
        'Longitude': -118.25
    }

    result=predict_house_value(list(sample.values()))

    print("Predicted value:", result)
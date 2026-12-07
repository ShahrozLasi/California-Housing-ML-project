import os
import pandas as pd
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_california_housing
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score)

def train_model():
    # 1. Load dataset

    housing = fetch_california_housing(as_frame=True)
    df = housing.frame

    X=df.drop('MedHouseVal', axis=1)
    y=df['MedHouseVal']

    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y , 
                                                        test_size=0.2, 
                                                        random_state=42)

    # 3. Define models

    models = {
        'Linear Regression': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LinearRegression())
        ]),
        'Decision Tree': DecisionTreeRegressor(random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100,
                                               random_state=42,
                                               n_jobs=-1)}

    results=[]

    # 4. Train and Evaluate
    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions=model.predict(X_test)

        mae=mean_absolute_error(y_test, predictions)

        rmse=np.sqrt(mean_squared_error(y_test, predictions))

        r2=r2_score(y_test, predictions)

        results.append({
                'name': name,
                'model': model,
                'MAE': mae,
                'RMSE': rmse,   
                'R2': r2
            })

        print(f'{name})')
        print(f'MAE: {mae:.4f}')
        print(f'RMSE: {rmse:.4f}')
        print(f'R2: {r2:.4f}')

    # 5. Select model with lowest RMSE
    best_result=min(results, key=lambda result: result['RMSE'])

    print(f'\nBest Model: {best_result["name"]}')

    # Save the model an feature names

    os.makedirs('models', exist_ok=True)

    artifacts={
        'model': best_result['model'],
        'feature_names': list(X.columns),
        'model_name': best_result['name']
    }

    joblib.dump(artifacts, 'models/housing_model.joblib')

    print("\nModel saved successfully!")

if __name__ == "__main__":
    train_model()
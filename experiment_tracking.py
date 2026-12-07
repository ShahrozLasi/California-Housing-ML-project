import mlflow
from mlflow.metrics import rmse
import mlflow.sklearn

mlflow.set_experiment('California Housing')

with mlflow.start_run():

    mlflow.log_param('model_name', name)

    mlflow.log_metric('MAE', mae)
    mlflow.log_metric('RMSE', rmse)
    mlflow.log_metric('R2', r2)

    mlflow.sklearn.log_model(model, artifact_path='model')
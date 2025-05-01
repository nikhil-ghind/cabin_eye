"""MLflow model registry helpers."""
import mlflow
import mlflow.pytorch


def register_model(run_id: str, artifact_path: str, model_name: str, stage: str = "Staging"):
    model_uri = f"runs:/{run_id}/{artifact_path}"
    result = mlflow.register_model(model_uri, model_name)
    client = mlflow.MlflowClient()
    client.transition_model_version_stage(
        name=model_name,
        version=result.version,
        stage=stage,
    )
    print(f"Registered {model_name} v{result.version} → {stage}")
    return result


def list_registered_models():
    client = mlflow.MlflowClient()
    for rm in client.search_registered_models():
        print(f"{rm.name}: {[v.current_stage for v in rm.latest_versions]}")

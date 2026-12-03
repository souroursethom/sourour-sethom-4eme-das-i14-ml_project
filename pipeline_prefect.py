import sys
import subprocess
import argparse

from pathlib import Path
from prefect import task, flow

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
    predict,
)

# ==========================================
# 1. TASKS PREFECT
# ==========================================


@task
def fetch_project():
    print("Recuperation du projet depuis GitHub...")
    subprocess.run(
        ["git", "pull", "--ff-only", "origin", "main"],
        check=True,
    )
    print("Projet mis a jour avec succes.")


@task
def install_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
        ],
        check=True,
    )


@task
def format_code():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "black",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
            "test_model_pipeline.py",
        ],
        check=True,
    )


@task
def check_code_quality():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=88",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
            "test_model_pipeline.py",
        ],
        check=True,
    )


@task
def check_security():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
            "-ll",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


@task
def run_tests():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "test_model_pipeline.py",
            "-v",
        ],
        check=True,
    )


@task
def prepare_data_task():
    return prepare_data()


@task
def train_model_task(x_train, y_train):
    return train_model(x_train, y_train)


@task
def save_model_task(model):
    save_model(model)


@task
def load_model_task():
    return load_model()


@task
def evaluate_model_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


@task
def predict_task(model, features):
    return predict(model, features)


@task
def clean_artifacts():
    for filename in ["model.joblib", "scaler.joblib"]:
        path = Path(filename)

        if path.exists():
            path.unlink()
            print(f"{filename} deleted.")
        else:
            print(f"{filename} does not exist.")


# ==========================================
# 2. FLOWS PREFECT
# ==========================================


# Flow 1 : Pipeline complet
@flow(name="all", log_prints=True)
def all_flow():
    fetch_project()
    install_dependencies()

    format_code()
    check_code_quality()
    check_security()
    run_tests()

    x_train, x_test, y_train, y_test = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)

    evaluate_model_task(model, x_test, y_test)


# Flow 2 : Entrainement
@flow(name="train", log_prints=True)
def train_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)


# Flow 3 : Evaluation
@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()

    model = load_model_task()

    evaluate_model_task(model, x_test, y_test)


# Flow 4 : Prediction
@flow(name="predict", log_prints=True)
def predict_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()

    model = load_model_task()

    predictions = predict_task(model, x_test)

    print("Predictions :", predictions[:10])


# Flow 5 : Installation
@flow(name="install", log_prints=True)
def install_flow():
    install_dependencies()


# Flow 6 : Verification du code
@flow(name="code", log_prints=True)
def code_flow():
    format_code()
    check_code_quality()
    check_security()
    run_tests()


# Flow 7 : Nettoyage
@flow(name="clean", log_prints=True)
def clean_flow():
    clean_artifacts()


# ==========================================
# 3. EXECUTION DEPUIS LE TERMINAL
# ==========================================


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline MLOps avec Prefect")

    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "train",
            "evaluate",
            "predict",
            "install",
            "code",
            "clean",
        ],
        required=True,
    )

    args = parser.parse_args()

    flows = {
        "all": all_flow,
        "train": train_flow,
        "evaluate": evaluate_flow,
        "predict": predict_flow,
        "install": install_flow,
        "code": code_flow,
        "clean": clean_flow,
    }

    flows[args.flow]()

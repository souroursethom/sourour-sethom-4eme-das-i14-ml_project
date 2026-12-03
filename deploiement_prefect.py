from prefect import flow
from prefect.schedules import Cron


if __name__ == "__main__":

    deployments = [
        ("all", "all_flow", "0 2 * * *"),
        ("train", "train_flow", "0 3 * * 1"),
        ("predict", "predict_flow", "0 * * * *"),
        ("evaluate", "evaluate_flow", None),
        ("install", "install_flow", None),
        ("clean", "clean_flow", None),
        ("code", "code_flow", None),
    ]

    for name, function, cron in deployments:

        schedules = (
            [Cron(cron, timezone="Africa/Tunis")]
            if cron
            else []
        )

        flow.from_source(
            source=".",
            entrypoint=f"pipeline_prefect.py:{function}",
        ).deploy(
            name=name,
            work_pool_name="ml-pool",
            schedules=schedules,
        )

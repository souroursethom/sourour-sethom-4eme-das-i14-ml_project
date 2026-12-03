from prefect import flow


if __name__ == "__main__":
    flow.from_source(
        source=".",
        entrypoint="pipeline_prefect.py:all_flow",
    ).deploy(
        name="ml-pipeline-daily",
        work_pool_name="ml-pool",
        cron="0 8 * * *",
    )

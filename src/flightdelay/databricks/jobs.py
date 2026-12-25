"""Check the user's Databricks job and start it without changing it."""

import logging
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import PurePosixPath
from typing import Protocol, runtime_checkable

import requests
from databricks.sdk.errors import DatabricksError
from databricks.sdk.service.jobs import Job, QueueSettings, Run, Task, Wait

from flightdelay.databricks.errors import JobAction, JobRefusedError, JobRequestError

logger = logging.getLogger(__name__)

SDK_FAILURES = (DatabricksError, requests.RequestException, TimeoutError)


@runtime_checkable
class Jobs(Protocol):
    def get(self, job_id: int) -> Job: ...

    def run_now(
        self, job_id: int, *, queue: QueueSettings | None = None
    ) -> Wait[Run]: ...

    def get_run(self, run_id: int) -> Run: ...


@dataclass(slots=True, kw_only=True, frozen=True)
class JobOptions:
    notebooks: tuple[str, ...] = (
        "01_bronze_raw_data_ingestion",
        "02_silver_transformations",
        "03_gold_feature_engineering",
    )


@dataclass(slots=True, kw_only=True, frozen=True)
class StartedRun:
    run_id: int
    url: str | None


@contextmanager
def translate_failures(action: JobAction, job_id: int) -> Generator[None]:
    try:
        yield
    except SDK_FAILURES as err:
        raise JobRequestError(action=action, job_id=job_id, error=err) from err


def name_notebook(task: Task) -> str | None:
    if task.disabled or task.notebook_task is None:
        return None
    return PurePosixPath(task.notebook_task.notebook_path).name.removesuffix(".ipynb")


def find_upstream_keys(
    task_key: str, parents: dict[str, tuple[str, ...]]
) -> frozenset[str]:
    found: set[str] = set()
    pending = list(parents.get(task_key, ()))
    while len(pending) > 0:
        key = pending.pop()
        if key in found:
            continue
        found.add(key)
        pending.extend(parents.get(key, ()))
    return frozenset(found)


def runs_in_order(tasks: tuple[Task, ...], notebooks: tuple[str, ...]) -> bool:
    parents = {
        task.task_key: tuple(edge.task_key for edge in task.depends_on or ())
        for task in tasks
    }
    stages = tuple(
        frozenset(task.task_key for task in tasks if name_notebook(task) == notebook)
        for notebook in notebooks
    )
    if not all(stages):
        return False
    return all(
        earlier <= find_upstream_keys(key, parents)
        for earlier, later in pairwise(stages)
        for key in later
    )


def find_refusal(job: Job, job_id: int, options: JobOptions) -> JobRefusedError | None:
    settings = job.settings
    tasks = tuple(settings.tasks or ()) if settings is not None else ()
    if runs_in_order(tasks, options.notebooks):
        return None
    found = tuple(name for task in tasks if (name := name_notebook(task)) is not None)
    return JobRefusedError(job_id=job_id, expected=options.notebooks, found=found)


def find_run_url(client: Jobs, run_id: int) -> str | None:
    try:
        return client.get_run(run_id).run_page_url
    except SDK_FAILURES as err:
        logger.warning(
            "run %s started but its link lookup failed: %s", run_id, type(err).__name__
        )
        return None


def start_job(
    client: Jobs, job_id: int, options: JobOptions | None = None
) -> StartedRun:
    settings = options if options is not None else JobOptions()
    with translate_failures(JobAction.GET, job_id):
        job = client.get(job_id)
    if refusal := find_refusal(job, job_id, settings):
        raise refusal
    with translate_failures(JobAction.RUN_NOW, job_id):
        waiter = client.run_now(job_id, queue=QueueSettings(enabled=True))
    run_id = waiter.response.run_id
    return StartedRun(run_id=run_id, url=find_run_url(client, run_id))

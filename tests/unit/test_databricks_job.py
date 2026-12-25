from collections.abc import Callable
from dataclasses import dataclass, field

import pytest
import requests
from databricks.sdk.errors import DatabricksError, NotFound, PermissionDenied
from databricks.sdk.mixins.jobs import JobsExt
from databricks.sdk.service.jobs import (
    Job,
    JobSettings,
    NotebookTask,
    QueueSettings,
    Run,
    RunNowResponse,
    Task,
    TaskDependency,
    Wait,
)

from flightdelay.databricks.errors import JobAction, JobRefusedError, JobRequestError
from flightdelay.databricks.jobs import Jobs, StartedRun, start_job

JOB_ID = 77
RUN_ID = 901
RUN_URL = "https://example.invalid/jobs/77/runs/901"
SECRET = "https://private-workspace.invalid"
BRONZE = "01_bronze_raw_data_ingestion"
SILVER = "02_silver_transformations"
GOLD = "03_gold_feature_engineering"


def refuse_waiting(**kwargs: object) -> Run:
    pytest.fail("the job run was waited for")


@dataclass(slots=True, kw_only=True, frozen=True)
class Failures:
    get: Exception | None = None
    run_now: Exception | None = None
    get_run: Exception | None = None


@dataclass(slots=True, kw_only=True)
class FakeJobs:
    job: Job
    failures: Failures = field(default_factory=Failures)
    started: list[tuple[int, QueueSettings | None]] = field(default_factory=list)

    def get(self, job_id: int) -> Job:
        if self.failures.get is not None:
            raise self.failures.get
        return self.job

    def run_now(self, job_id: int, *, queue: QueueSettings | None = None) -> Wait[Run]:
        if self.failures.run_now is not None:
            raise self.failures.run_now
        self.started.append((job_id, queue))
        return Wait(
            refuse_waiting, response=RunNowResponse(run_id=RUN_ID), run_id=RUN_ID
        )

    def get_run(self, run_id: int) -> Run:
        if self.failures.get_run is not None:
            raise self.failures.get_run
        return Run(run_id=run_id, run_page_url=RUN_URL)


def make_task(
    key: str,
    notebook: str | None = None,
    after: tuple[str, ...] = (),
    *,
    disabled: bool | None = None,
) -> Task:
    return Task(
        task_key=key,
        depends_on=[TaskDependency(task_key=parent) for parent in after] or None,
        notebook_task=None
        if notebook is None
        else NotebookTask(notebook_path=f"/Workspace/Users/someone/{notebook}"),
        disabled=disabled,
    )


def make_job(*tasks: Task) -> Job:
    return Job(job_id=JOB_ID, settings=JobSettings(tasks=list(tasks)))


CHAIN = (
    make_task("bronze", BRONZE),
    make_task("silver", SILVER, ("bronze",)),
    make_task("gold", GOLD, ("silver",)),
)


@pytest.fixture
def build_client() -> Callable[..., FakeJobs]:
    def build(
        tasks: tuple[Task, ...] = CHAIN, failures: Failures | None = None
    ) -> FakeJobs:
        return FakeJobs(job=make_job(*tasks), failures=failures or Failures())

    return build


class TestStartJob:
    def test_starts_once_queued_and_returns_the_run_and_link(
        self, build_client: Callable[..., FakeJobs]
    ) -> None:
        client = build_client()

        result = start_job(client, JOB_ID)

        assert result == StartedRun(run_id=RUN_ID, url=RUN_URL)
        assert client.started == [(JOB_ID, QueueSettings(enabled=True))]

    @pytest.mark.parametrize(
        "tasks",
        [
            pytest.param(
                (
                    make_task("gold", f"{GOLD}.ipynb", ("silver",)),
                    make_task("silver", f"{SILVER}.ipynb", ("bronze",)),
                    make_task("bronze", f"{BRONZE}.ipynb"),
                ),
                id="ipynb-suffix-listed-backwards",
            ),
            pytest.param(
                (
                    make_task("setup", "00_setup"),
                    make_task("bronze", BRONZE, ("setup",)),
                    make_task("check", after=("bronze",)),
                    make_task("silver", SILVER, ("check",)),
                    make_task("audit", "audit", ("silver",)),
                    make_task("gold", GOLD, ("audit",)),
                    make_task("train", "04_train", ("gold",)),
                ),
                id="other-tasks-around-and-between",
            ),
        ],
    )
    def test_starts_a_job_that_runs_the_three_in_order(
        self, build_client: Callable[..., FakeJobs], tasks: tuple[Task, ...]
    ) -> None:
        client = build_client(tasks)

        start_job(client, JOB_ID)

        assert len(client.started) == 1

    @pytest.mark.parametrize(
        ("tasks", "found"),
        [
            pytest.param((), (), id="no-tasks"),
            pytest.param(CHAIN[:2], (BRONZE, SILVER), id="gold-missing"),
            pytest.param(
                (CHAIN[0], CHAIN[1], make_task("gold", "other", ("silver",))),
                (BRONZE, SILVER, "other"),
                id="gold-replaced",
            ),
            pytest.param(
                (
                    make_task("bronze", BRONZE, disabled=True),
                    CHAIN[1],
                    CHAIN[2],
                ),
                (SILVER, GOLD),
                id="bronze-disabled",
            ),
            pytest.param(
                (
                    make_task("bronze", BRONZE),
                    make_task("silver", SILVER),
                    make_task("gold", GOLD),
                ),
                (BRONZE, SILVER, GOLD),
                id="side-by-side",
            ),
            pytest.param(
                (
                    make_task("silver", SILVER),
                    make_task("bronze", BRONZE, ("silver",)),
                    make_task("gold", GOLD, ("bronze",)),
                ),
                (SILVER, BRONZE, GOLD),
                id="silver-before-bronze",
            ),
            pytest.param(
                (CHAIN[0], CHAIN[1], make_task("gold", GOLD, ("bronze",))),
                (BRONZE, SILVER, GOLD),
                id="gold-beside-silver",
            ),
            pytest.param(
                (*CHAIN, make_task("again", SILVER)),
                (BRONZE, SILVER, GOLD, SILVER),
                id="second-silver-unordered",
            ),
        ],
    )
    def test_refuses_and_names_the_notebooks(
        self,
        build_client: Callable[..., FakeJobs],
        tasks: tuple[Task, ...],
        found: tuple[str, ...],
    ) -> None:
        client = build_client(tasks)

        with pytest.raises(JobRefusedError) as raised:
            start_job(client, JOB_ID)

        assert client.started == []
        assert raised.value.expected == (BRONZE, SILVER, GOLD)
        assert raised.value.found == found
        assert ", ".join((BRONZE, SILVER, GOLD)) in str(raised.value)
        assert f"found: {', '.join(found) or 'none'}" in str(raised.value)
        assert "someone" not in str(raised.value)
        assert str(JOB_ID) not in str(raised.value)

    @pytest.mark.parametrize(
        ("failures", "action"),
        [
            pytest.param(
                Failures(get=NotFound(SECRET)),
                JobAction.GET,
                id="get-not-found",
            ),
            pytest.param(
                Failures(get=requests.ConnectionError(SECRET)),
                JobAction.GET,
                id="get-connection",
            ),
            pytest.param(
                Failures(run_now=PermissionDenied(SECRET)),
                JobAction.RUN_NOW,
                id="run-denied",
            ),
            pytest.param(
                Failures(run_now=TimeoutError(SECRET)),
                JobAction.RUN_NOW,
                id="run-retries-spent",
            ),
        ],
    )
    def test_wraps_failed_calls_without_the_original_text(
        self,
        build_client: Callable[..., FakeJobs],
        failures: Failures,
        action: JobAction,
    ) -> None:
        client = build_client(failures=failures)

        with pytest.raises(JobRequestError) as raised:
            start_job(client, JOB_ID)

        assert raised.value.action == action
        assert SECRET not in str(raised.value)
        assert str(JOB_ID) not in str(raised.value)
        assert action in str(raised.value)
        cause = failures.get or failures.run_now
        assert type(cause).__name__ in str(raised.value)
        assert raised.value.__cause__ is cause
        assert client.started == []

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(DatabricksError(SECRET), id="databricks"),
            pytest.param(requests.ConnectionError(SECRET), id="connection"),
            pytest.param(TimeoutError(SECRET), id="retries-spent"),
        ],
    )
    def test_keeps_the_run_id_when_only_the_link_fails(
        self,
        build_client: Callable[..., FakeJobs],
        caplog: pytest.LogCaptureFixture,
        error: Exception,
    ) -> None:
        client = build_client(failures=Failures(get_run=error))

        result = start_job(client, JOB_ID)

        assert result == StartedRun(run_id=RUN_ID, url=None)
        assert len(client.started) == 1
        assert SECRET not in caplog.text


def test_sdk_jobs_api_satisfies_the_protocol() -> None:
    assert issubclass(JobsExt, Jobs)

"""Restoring and saving the stored state around one ingest run."""

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import databricks.sdk
import pytest
import requests
from conftest import FakeStateClient, SharedFolder, read_report
from databricks.sdk.errors import PermissionDenied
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

from flightdelay.cli import main
from flightdelay.databricks.errors import VolumeAction
from flightdelay.databricks.state import StateOptions, read_latest_state
from flightdelay.ingestion.common.domain import Downloader
from flightdelay.storage.domain import StorageOptions
from flightdelay.storage.store import create_store

HOST = "https://secret-workspace.invalid"
NOTEBOOKS = (
    "01_bronze_raw_data_ingestion",
    "02_silver_transformations",
    "03_gold_feature_engineering",
)
STATE = StateOptions().root
MANIFESTS = StateOptions().manifests_path
FIRST = f"{MANIFESTS}/00000001.json"
SECOND = f"{MANIFESTS}/00000002.json"
EMPTY_STATE = b'{"schema_version": 1, "records": []}'
JANUARY = ("--from", "2023-01", "--until", "2023-01")
SAVED = [
    "airports/current",
    "weather/2023/ATL",
    "weather/2023/JFK",
    "weather_year/2023",
]


@dataclass(slots=True, kw_only=True)
class FakeVolume(FakeStateClient):
    refused_uploads: dict[str, Exception] = field(default_factory=dict)
    rival_paths: list[str] = field(default_factory=list)

    def upload_from(
        self, file_path: str, source_path: str, *, overwrite: bool | None = None
    ) -> None:
        for prefix, error in self.refused_uploads.items():
            if file_path.startswith(prefix):
                raise error
        FakeStateClient.upload_from(self, file_path, source_path, overwrite=overwrite)

    def delete(self, file_path: str) -> None:
        del self.contents[file_path]


@dataclass(slots=True, kw_only=True, frozen=True)
class FakeJobs:
    started: list[int] = field(default_factory=list)

    def get(self, job_id: int) -> Job:
        tasks = [
            Task(
                task_key=name,
                notebook_task=NotebookTask(notebook_path=f"/Workspace/{name}"),
                depends_on=[
                    TaskDependency(task_key=parent)
                    for parent in NOTEBOOKS[:position][-1:]
                ],
            )
            for position, name in enumerate(NOTEBOOKS)
        ]
        return Job(job_id=job_id, settings=JobSettings(tasks=tasks))

    def run_now(self, job_id: int, *, queue: QueueSettings | None = None) -> Wait[Run]:
        self.started.append(job_id)
        return Wait(Run, response=RunNowResponse(run_id=1), run_id=1)

    def get_run(self, run_id: int) -> Run:
        return Run(run_id=run_id)


@dataclass(slots=True, kw_only=True, frozen=True)
class FakeWorkspace:
    files: FakeVolume = field(default_factory=FakeVolume)
    jobs: FakeJobs = field(default_factory=FakeJobs)

    def connect(self) -> FakeWorkspace:
        return self


@dataclass(slots=True, kw_only=True, frozen=True)
class FakeResponse:
    content: bytes

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exception: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None


@dataclass(slots=True, kw_only=True)
class FakeWeb:
    files: FakeVolume
    airports: bytes
    weather: bytes
    calls_before: list[tuple[tuple[VolumeAction, str], ...]] = field(
        default_factory=list
    )

    def get(self, url: str, **options: object) -> FakeResponse:
        self.calls_before.append(tuple(self.files.calls))
        for path in self.files.rival_paths:
            self.files.add_file(path, EMPTY_STATE)
        if url.endswith("airports.csv"):
            return FakeResponse(content=self.airports)
        return FakeResponse(content=self.weather)


@dataclass(slots=True, kw_only=True, frozen=True)
class Outcome:
    code: int
    printed: Mapping[str, object]

    def part(self, group: str, name: str) -> Mapping[str, object]:
        steps = self.printed[group]
        assert isinstance(steps, dict)
        return steps[name]

    def statuses(self) -> dict[str, object]:
        return {
            "restore": self.part("state", "restore")["status"],
            "save": self.part("state", "save")["status"],
            "upload": self.part("databricks", "upload")["status"],
            "job": self.part("databricks", "job")["status"],
        }


@dataclass(slots=True, kw_only=True, frozen=True)
class Ingest:
    root: Path
    capsys: pytest.CaptureFixture[str]

    def __call__(self, *options: str) -> Outcome:
        code = main(["ingest", "--root", str(self.root), *JANUARY, *options])
        return Outcome(code=code, printed=read_report(self.capsys))


def raw_uploads(files: FakeVolume) -> list[str]:
    return [
        path
        for path in files.called_paths(VolumeAction.UPLOAD)
        if not path.startswith(STATE)
    ]


@pytest.fixture
def workspace(
    monkeypatch: pytest.MonkeyPatch, shared_folder: SharedFolder
) -> FakeWorkspace:
    fake = FakeWorkspace()
    shared_folder.copy_to_volume(fake.files)
    monkeypatch.setenv("DATABRICKS_HOST", HOST)
    monkeypatch.setenv("DATABRICKS_PIPELINE_JOB_ID", "77")
    monkeypatch.setattr(databricks.sdk, "WorkspaceClient", fake.connect)
    return fake


@pytest.fixture
def stored_state(workspace: FakeWorkspace) -> None:
    workspace.files.add_file(FIRST, EMPTY_STATE)


@pytest.fixture(autouse=True)
def web(
    monkeypatch: pytest.MonkeyPatch,
    workspace: FakeWorkspace,
    airport_downloader: Downloader,
    weather_downloader: Downloader,
) -> FakeWeb:
    fake = FakeWeb(
        files=workspace.files,
        airports=airport_downloader.fetch("source"),
        weather=weather_downloader.fetch("source"),
    )
    monkeypatch.setattr(requests.Session, "get", fake.get)
    return fake


@pytest.fixture
def ingest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Ingest:
    return Ingest(root=tmp_path.joinpath("lake"), capsys=capsys)


@pytest.fixture
def local_partitions(ingest: Ingest, monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as unconfigured:
        unconfigured.delenv("DATABRICKS_HOST")
        ingest()


@pytest.fixture
def failing_airports(web: FakeWeb) -> None:
    web.airports = b"not,airports\n1,2\n"


@pytest.fixture
def failing_weather(web: FakeWeb) -> None:
    web.weather = b"not weather"


class TestConfiguredRun:
    @pytest.mark.usefixtures("stored_state")
    def test_restores_before_downloading_and_saves_before_uploading(
        self, ingest: Ingest, workspace: FakeWorkspace, web: FakeWeb
    ) -> None:
        outcome = ingest()
        before = web.calls_before[0]
        uploads = workspace.files.called_paths(VolumeAction.UPLOAD)
        assert outcome.code == 0
        assert (VolumeAction.DOWNLOAD, FIRST) in before
        assert VolumeAction.UPLOAD not in [action for action, _ in before]
        assert uploads.index(SECOND) < uploads.index(raw_uploads(workspace.files)[0])
        assert outcome.part("state", "restore") == {
            "status": "done",
            "reason": None,
            "number": 1,
            "partitions": 0,
        }
        assert outcome.part("state", "save") == {
            "status": "done",
            "reason": None,
            "number": 2,
            "uploaded": 2 * len(SAVED),
            "already_present": 0,
        }

    def test_first_copy_saves_the_local_store_as_state_one(
        self,
        ingest: Ingest,
        workspace: FakeWorkspace,
        local_partitions: None,
    ) -> None:
        outcome = ingest("--first-copy")
        version = read_latest_state(workspace.files)
        assert outcome.code == 0
        assert outcome.statuses() == {
            "restore": "skipped",
            "save": "done",
            "upload": "done",
            "job": "done",
        }
        assert outcome.printed["skipped"] == ["flights"]
        assert version is not None
        assert version.number == 1
        assert [
            f"{record.dataset}/{record.partition_key}" for record in version.records
        ] == sorted(SAVED)

    @pytest.mark.usefixtures("stored_state", "failing_weather")
    def test_partly_failed_collection_saves_the_completed_partitions(
        self, ingest: Ingest, workspace: FakeWorkspace
    ) -> None:
        outcome = ingest()
        version = read_latest_state(workspace.files)
        assert outcome.code == 1
        assert outcome.statuses() == {
            "restore": "done",
            "save": "done",
            "upload": "done",
            "job": "held_back",
        }
        assert version is not None
        assert [record.partition_key for record in version.records] == ["current"]

    @pytest.mark.usefixtures("stored_state", "failing_airports")
    def test_failed_airports_collection_holds_back_the_job(
        self, ingest: Ingest, workspace: FakeWorkspace
    ) -> None:
        outcome = ingest()
        failed = outcome.printed["failed"]
        assert outcome.code == 1
        assert isinstance(failed, list)
        assert [failure["label"] for failure in failed] == [
            "airports/current",
            "weather",
        ]
        assert outcome.part("databricks", "job")["status"] == "held_back"
        assert workspace.jobs.started == []


class TestNothingKeptLocally:
    @pytest.mark.usefixtures("stored_state")
    def test_a_configured_run_leaves_no_data_behind(
        self, ingest: Ingest, workspace: FakeWorkspace
    ) -> None:
        assert ingest().code == 0
        assert not ingest.root.exists()

    @pytest.mark.usefixtures("stored_state")
    def test_stored_data_is_not_downloaded_again(
        self, ingest: Ingest, workspace: FakeWorkspace, web: FakeWeb
    ) -> None:
        ingest()
        workspace.files.calls.clear()
        web.calls_before.clear()

        outcome = ingest()

        fetched = workspace.files.called_paths(VolumeAction.DOWNLOAD)
        assert outcome.code == 0
        assert outcome.printed["collected"] == []
        assert outcome.printed["skipped"] == ["flights"]
        assert web.calls_before == []
        assert [path for path in fetched if "/flights/" in path] == []
        assert [path for path in fetched if "/weather/" in path] == []

    @pytest.mark.usefixtures("stored_state")
    def test_flights_alone_downloads_no_shared_files(
        self, ingest: Ingest, workspace: FakeWorkspace, web: FakeWeb
    ) -> None:
        outcome = ingest("--source", "flights")
        fetched = workspace.files.called_paths(VolumeAction.DOWNLOAD)
        assert outcome.code == 0
        assert outcome.printed["skipped"] == ["flights"]
        assert outcome.printed["collected"] == []
        assert web.calls_before == []
        assert [path for path in fetched if "/raw/bts/" in path] == []

    def test_first_copy_of_flights_alone_downloads_no_shared_files(
        self, ingest: Ingest, workspace: FakeWorkspace, local_partitions: None
    ) -> None:
        workspace.files.calls.clear()
        outcome = ingest("--first-copy", "--source", "flights")
        fetched = workspace.files.called_paths(VolumeAction.DOWNLOAD)
        assert outcome.code == 0
        assert outcome.printed["skipped"] == ["flights"]
        assert [path for path in fetched if "/raw/bts/" in path] == []


class TestStoppedBeforeCollecting:
    def assert_stopped(
        self, outcome: Outcome, workspace: FakeWorkspace, web: FakeWeb, reason: str
    ) -> None:
        restore = outcome.part("state", "restore")
        assert outcome.code == 1
        assert outcome.statuses() == {
            "restore": "failed",
            "save": "held_back",
            "upload": "held_back",
            "job": "held_back",
        }
        assert reason in str(restore["reason"])
        assert outcome.part("databricks", "upload")["reason"] == "restore failed"
        assert outcome.printed["collected"] == []
        assert outcome.printed["already_complete"] == []
        assert web.calls_before == []
        assert workspace.files.called_paths(VolumeAction.UPLOAD) == []
        assert workspace.jobs.started == []
        assert HOST not in json.dumps(outcome.printed)

    def test_missing_state_names_the_first_copy_option(
        self, ingest: Ingest, workspace: FakeWorkspace, web: FakeWeb
    ) -> None:
        self.assert_stopped(ingest(), workspace, web, "--first-copy")

    @pytest.mark.usefixtures("stored_state")
    def test_failed_restore(
        self,
        ingest: Ingest,
        workspace: FakeWorkspace,
        web: FakeWeb,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        workspace.files.failures[FIRST] = PermissionDenied(HOST)
        outcome = ingest()
        self.assert_stopped(outcome, workspace, web, "Databricks download failed")
        assert HOST not in caplog.text
        assert "Traceback" not in caplog.text

    @pytest.mark.usefixtures("stored_state", "local_partitions")
    def test_first_copy_over_stored_state(
        self, ingest: Ingest, workspace: FakeWorkspace, web: FakeWeb
    ) -> None:
        web.calls_before.clear()
        outcome = ingest("--first-copy")
        self.assert_stopped(outcome, workspace, web, "already exists")

    def test_first_copy_of_an_empty_store(
        self, ingest: Ingest, workspace: FakeWorkspace, web: FakeWeb
    ) -> None:
        outcome = ingest("--first-copy")
        self.assert_stopped(outcome, workspace, web, "check --root")

    def test_first_copy_without_databricks(
        self,
        ingest: Ingest,
        workspace: FakeWorkspace,
        web: FakeWeb,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("DATABRICKS_HOST")
        monkeypatch.delenv("DATABRICKS_PIPELINE_JOB_ID")
        outcome = ingest("--first-copy")
        assert outcome.code == 1
        assert outcome.statuses() == {
            "restore": "failed",
            "save": "held_back",
            "upload": "held_back",
            "job": "skipped",
        }
        assert "DATABRICKS_HOST" in str(outcome.part("state", "restore")["reason"])
        assert web.calls_before == []
        assert workspace.files.calls == []
        assert not create_store(StorageOptions(root=ingest.root)).manifest.records()


@pytest.mark.usefixtures("stored_state")
class TestFailedSave:
    def test_refused_save_holds_back_the_upload_and_the_job(
        self, ingest: Ingest, workspace: FakeWorkspace
    ) -> None:
        workspace.files.rival_paths.append(SECOND)
        outcome = ingest()
        assert outcome.code == 1
        assert outcome.printed["collected"] == SAVED
        assert outcome.statuses() == {
            "restore": "done",
            "save": "failed",
            "upload": "held_back",
            "job": "held_back",
        }
        assert "newer state exists" in str(outcome.part("state", "save")["reason"])
        assert outcome.part("databricks", "job")["reason"] == "save refused"
        assert raw_uploads(workspace.files) == []
        assert workspace.jobs.started == []

    @pytest.mark.parametrize(
        ("error", "reason"),
        [
            pytest.param(PermissionDenied(HOST), "Databricks upload failed", id="sdk"),
            pytest.param(RuntimeError(HOST), "RuntimeError", id="unexpected"),
        ],
    )
    def test_other_failed_save_still_uploads_and_starts_the_job(
        self,
        ingest: Ingest,
        workspace: FakeWorkspace,
        caplog: pytest.LogCaptureFixture,
        error: Exception,
        reason: str,
    ) -> None:
        caplog.set_level(logging.INFO)
        workspace.files.refused_uploads[STATE] = error
        outcome = ingest()
        assert outcome.code == 1
        assert outcome.statuses() == {
            "restore": "done",
            "save": "failed",
            "upload": "done",
            "job": "done",
        }
        assert str(outcome.part("state", "save")["reason"]).startswith(reason)
        assert workspace.jobs.started == [77]
        assert HOST not in json.dumps(outcome.printed)
        assert HOST not in caplog.text
        assert "Traceback" not in caplog.text

"""The monthly run from the first stored copy to two clean machines."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import databricks.sdk
import pandas as pd
import pytest
import requests
from conftest import (
    FakeStateClient,
    FlightDownloader,
    PayloadDownloader,
    zip_flights,
)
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
from flightdelay.databricks.state import StateOptions, read_latest_state
from flightdelay.ingestion.common.domain import Downloader, RequestParams
from flightdelay.storage.domain import BatchPair, Dataset, Partition, StorageOptions
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import create_store

NOTEBOOKS = (
    "01_bronze_raw_data_ingestion",
    "02_silver_transformations",
    "03_gold_feature_engineering",
)
MANIFESTS = StateOptions().manifests_path
BTS = "https://www.transtats.bts.gov/PREZIP"
AIRPORT_LIST = "https://davidmegginson.github.io/ourairports-data/airports.csv"
WEATHER_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
NEW_AIRPORT_ROW = (
    b"ORD,KORD,Chicago,large_airport,41.9,-87.9,672.0,US,US-IL,Chicago,yes\n"
)


@dataclass(slots=True, kw_only=True)
class FakeVolume(FakeStateClient):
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


def describe_address(url: str, params: RequestParams | None) -> str:
    if params is None:
        return url
    names = ("latitude", "longitude", "start_date", "end_date")
    query = "&".join(f"{name}={params[name]}" for name in names)
    return f"{url}?{query}"


@dataclass(slots=True, kw_only=True, frozen=True)
class FakeWeb:
    flights: Downloader
    airports: Downloader
    weather: Downloader
    addresses: list[str] = field(default_factory=list)

    def get(
        self, url: str, *, params: RequestParams | None = None, timeout: float
    ) -> FakeResponse:
        self.addresses.append(describe_address(url, params))
        sources = {
            AIRPORT_LIST: self.airports,
            WEATHER_ARCHIVE: self.weather,
        }
        source = sources.get(url, self.flights)
        return FakeResponse(content=source.fetch(url, params))


@dataclass(slots=True, kw_only=True, frozen=True)
class Outcome:
    code: int
    printed: Mapping[str, object]
    addresses: tuple[str, ...]

    def status(self, group: str, name: str) -> object:
        steps = self.printed[group]
        assert isinstance(steps, dict)
        return steps[name]["status"]


@dataclass(slots=True, kw_only=True, frozen=True)
class Machine:
    root: Path
    web: FakeWeb
    capsys: pytest.CaptureFixture[str]

    def ingest(self, *options: str) -> Outcome:
        self.web.addresses.clear()
        code = main(["ingest", "--root", str(self.root), *options])
        return Outcome(
            code=code,
            printed=json.loads(self.capsys.readouterr().out),
            addresses=tuple(self.web.addresses),
        )

    def audit(self) -> int:
        code = main(["audit", "--root", str(self.root)])
        self.capsys.readouterr()
        return code

    def records(self) -> tuple[PartitionRecord, ...]:
        return create_store(StorageOptions(root=self.root)).manifest.records()

    def legacy_rows(self) -> dict[str, int]:
        return {
            record.partition_key: record.legacy_rows
            for record in self.records()
            if record.dataset == Dataset.FLIGHTS
        }


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch) -> FakeWorkspace:
    fake = FakeWorkspace()
    monkeypatch.setenv("DATABRICKS_HOST", "https://secret-workspace.invalid")
    monkeypatch.setenv("DATABRICKS_PIPELINE_JOB_ID", "77")
    monkeypatch.setattr(databricks.sdk, "WorkspaceClient", fake.connect)
    return fake


@pytest.fixture
def february_downloader(
    reporting_flight_frame: pd.DataFrame, marketing_frame: pd.DataFrame
) -> FlightDownloader:
    changes = {
        "Month": [2] * 3,
        "FlightDate": ["2023-02-01"] * 3,
        "Dest": ["JFK", "ATL", "ORD"],
    }
    return FlightDownloader(
        reporting=zip_flights(reporting_flight_frame.assign(**changes)),
        marketing=zip_flights(marketing_frame.assign(**changes)),
    )


@pytest.fixture
def web(
    monkeypatch: pytest.MonkeyPatch,
    february_downloader: FlightDownloader,
    airport_downloader: PayloadDownloader,
    weather_downloader: PayloadDownloader,
) -> FakeWeb:
    fake = FakeWeb(
        flights=february_downloader,
        airports=PayloadDownloader(
            payload=airport_downloader.payload + NEW_AIRPORT_ROW
        ),
        weather=weather_downloader,
    )
    monkeypatch.setattr(requests.Session, "get", fake.get)
    return fake


@pytest.fixture
def computer(
    tmp_path: Path,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
    flight_partition: Partition,
    flight_pair: BatchPair,
) -> Machine:
    root = tmp_path.joinpath("computer")
    store = create_store(StorageOptions(root=root))
    store.publish(flight_partition, (flight_pair,), provenance={"source": "fixture"})
    return Machine(root=root, web=web, capsys=capsys)


@pytest.fixture
def first_clean(
    tmp_path: Path, web: FakeWeb, capsys: pytest.CaptureFixture[str]
) -> Machine:
    return Machine(root=tmp_path.joinpath("first"), web=web, capsys=capsys)


@pytest.fixture
def second_clean(
    tmp_path: Path, web: FakeWeb, capsys: pytest.CaptureFixture[str]
) -> Machine:
    return Machine(root=tmp_path.joinpath("second"), web=web, capsys=capsys)


@pytest.fixture
def first_copy(workspace: FakeWorkspace, computer: Machine) -> Outcome:
    return computer.ingest("--from", "2023-01", "--until", "2023-01", "--first-copy")


@pytest.fixture
def first_run(first_copy: Outcome, first_clean: Machine) -> Outcome:
    return first_clean.ingest("--from", "2023-01", "--until", "2023-02")


@pytest.fixture
def second_run(first_run: Outcome, second_clean: Machine) -> Outcome:
    return second_clean.ingest("--from", "2023-01", "--until", "2023-02")


class TestFirstCleanMachine:
    def test_requests_only_the_missing_month_and_its_weather(
        self, first_copy: Outcome, first_run: Outcome
    ) -> None:
        assert first_copy.code == 0
        assert first_run.code == 0
        assert first_run.addresses == (
            f"{BTS}/On_Time_Marketing_Carrier_On_Time_Performance_"
            "Beginning_January_2018_2023_2.zip",
            f"{BTS}/On_Time_Reporting_Carrier_On_Time_Performance_"
            "1987_present_2023_2.zip",
            AIRPORT_LIST,
            f"{WEATHER_ARCHIVE}?latitude=41.9&longitude=-87.9"
            "&start_date=2023-01-01&end_date=2023-12-31",
        )
        assert first_run.printed["collected"] == [
            "flights/2023-02",
            "airports/current",
            "weather/2023/ORD",
            "weather_year/2023",
        ]


class TestSecondCleanMachine:
    def test_downloads_nothing_from_the_data_sources(self, second_run: Outcome) -> None:
        assert second_run.code == 0
        assert second_run.status("state", "restore") == "done"
        assert second_run.addresses == ()
        assert second_run.printed["collected"] == []

    @pytest.mark.usefixtures("second_run")
    def test_keeps_legacy_rows_and_leaves_nothing_behind(
        self,
        workspace: FakeWorkspace,
        computer: Machine,
        first_clean: Machine,
        second_clean: Machine,
    ) -> None:
        version = read_latest_state(workspace.files)
        assert version is not None
        legacy = {
            record.partition_key: record.legacy_rows
            for record in version.records
            if record.dataset == Dataset.FLIGHTS
        }
        assert computer.legacy_rows() == {"2023-01": 3}
        assert legacy == computer.legacy_rows() | {"2023-02": 0}
        assert not first_clean.root.exists()
        assert not second_clean.root.exists()

    @pytest.mark.usefixtures("second_run")
    def test_state_holds_two_manifests(self, workspace: FakeWorkspace) -> None:
        manifests = sorted(
            path for path in workspace.files.contents if path.startswith(MANIFESTS)
        )
        assert manifests == [
            f"{MANIFESTS}/00000001.json",
            f"{MANIFESTS}/00000002.json",
        ]


class TestFailedRestore:
    @pytest.mark.usefixtures("first_copy")
    def test_unreadable_state_collects_nothing(
        self, workspace: FakeWorkspace, first_clean: Machine
    ) -> None:
        refused = f"{MANIFESTS}/00000001.json"
        workspace.files.failures[refused] = PermissionDenied("refused")
        outcome = first_clean.ingest("--from", "2023-01", "--until", "2023-02")
        assert outcome.code == 1
        assert outcome.status("state", "restore") == "failed"
        assert "Databricks download failed" in str(outcome.printed["state"])
        assert outcome.printed["collected"] == []
        assert outcome.addresses == ()
        assert not first_clean.root.exists()

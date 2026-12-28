import json
import os
import re
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from threading import Lock

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from databricks.sdk import WorkspaceClient
from databricks.sdk.config import Config
from databricks.sdk.errors import AlreadyExists, NotFound
from databricks.sdk.service.files import DirectoryEntry

from flightdelay.databricks.errors import VolumeAction
from flightdelay.ingestion.common.domain import RequestParams
from flightdelay.ingestion.on_time.shared import (
    FolderFiles,
    PeriodRecord,
    SharedOptions,
    SharedSource,
)
from flightdelay.ingestion.on_time.transforms import prepare_flight_pair
from flightdelay.ingestion.weather.schemas import WeatherResponse
from flightdelay.ingestion.weather.transforms import prepare_weather_batches
from flightdelay.log import LOG_DIR_VARIABLE, reset_logging
from flightdelay.storage.domain import BatchPair, Dataset, Partition, StorageOptions
from flightdelay.storage.schemas import flight_source_schema
from flightdelay.storage.store import Store, create_store
from flightdelay.storage.util import file_hash


@pytest.fixture(autouse=True)
def isolated_logs(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> Generator[None]:
    monkeypatch.setenv(LOG_DIR_VARIABLE, str(tmp_path_factory.mktemp("logs")))
    yield
    reset_logging()


def read_report(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    output = capsys.readouterr().err
    reports = re.findall(
        r"^\d\d:\d\d:\d\d INFO[^{\n]*(\{\n.*?^\})$", output, re.M | re.S
    )
    return json.loads(reports[-1])


@dataclass(slots=True, kw_only=True, frozen=True)
class PayloadDownloader:
    payload: bytes

    def fetch(self, url: str, params: RequestParams | None = None) -> bytes:
        return self.payload


@dataclass(slots=True, kw_only=True)
class FakeStateClient:
    contents: dict[str, bytes] = field(default_factory=dict)
    directories: set[str] = field(default_factory=set)
    calls: list[tuple[VolumeAction, str]] = field(default_factory=list)
    failures: dict[str, Exception] = field(default_factory=dict)
    lock: Lock = field(default_factory=Lock)

    def add_file(self, path: str, content: bytes) -> None:
        self.contents[path] = content
        self.directories.update(str(parent) for parent in PurePosixPath(path).parents)

    def called_paths(self, action: VolumeAction) -> list[str]:
        return [path for called, path in self.calls if called == action]

    def record_call(self, action: VolumeAction, path: str) -> None:
        self.calls.append((action, path))
        if error := self.failures.get(path):
            raise error

    def list_directory_contents(self, directory_path: str) -> list[DirectoryEntry]:
        with self.lock:
            self.record_call(VolumeAction.LIST, directory_path)
            if directory_path not in self.directories:
                raise NotFound("no directory")
            folders = [
                DirectoryEntry(path=f"{path}/", is_directory=True)
                for path in sorted(self.directories)
                if path != directory_path
                and str(PurePosixPath(path).parent) == directory_path
            ]
            return folders + [
                DirectoryEntry(path=path, is_directory=False, file_size=len(content))
                for path, content in sorted(self.contents.items())
                if str(PurePosixPath(path).parent) == directory_path
            ]

    def create_directory(self, directory_path: str) -> None:
        with self.lock:
            self.record_call(VolumeAction.CREATE_DIRECTORY, directory_path)
            path = PurePosixPath(directory_path)
            self.directories.update(str(item) for item in (path, *path.parents))

    def upload_from(
        self, file_path: str, source_path: str, *, overwrite: bool | None = None
    ) -> None:
        content = Path(source_path).read_bytes()
        with self.lock:
            self.record_call(VolumeAction.UPLOAD, file_path)
            if overwrite is False and file_path in self.contents:
                raise AlreadyExists("file exists")
            self.add_file(file_path, content)

    def download_to(self, file_path: str, destination: str) -> None:
        with self.lock:
            self.record_call(VolumeAction.DOWNLOAD, file_path)
            if file_path not in self.contents:
                raise NotFound("no file")
            content = self.contents[file_path]
        Path(destination).write_bytes(content)


@pytest.fixture
def state_client() -> FakeStateClient:
    return FakeStateClient()


@dataclass(slots=True, kw_only=True, frozen=True)
class SharedFolder:
    root: Path

    @property
    def options(self) -> SharedOptions:
        return SharedOptions(root=str(self.root))

    def publish(self, frame: pd.DataFrame, year: int = 2023, month: int = 1) -> None:
        folder = Path(self.options.months_path).joinpath(
            f"year={year}", f"month={month:02d}"
        )
        folder.mkdir(parents=True, exist_ok=True)
        data = folder.joinpath(self.options.data_name)
        dated = frame.assign(
            Year=year, Month=month, FlightDate=f"{year}-{month:02d}-01"
        )
        schema = flight_source_schema(marketing=True)
        pq.write_table(
            pa.Table.from_pandas(dated, schema=schema, preserve_index=False), data
        )
        record = PeriodRecord(
            period=f"{year}-{month:02d}",
            file=self.options.data_name,
            rows=len(dated),
            sha256=file_hash(data),
            url=f"https://example.test/{year}_{month}.zip",
            downloaded_at="2024-11-02T14:03:05+00:00",
            source_sha256="0" * 64,
        )
        folder.joinpath(self.options.record_name).write_text(record.model_dump_json())

    def open(self) -> SharedSource:
        return SharedSource(files=FolderFiles(), options=self.options)

    def copy_to_volume(self, client: FakeStateClient) -> None:
        for path in sorted(self.root.rglob("*")):
            if path.is_file():
                name = path.relative_to(self.root).as_posix()
                client.add_file(f"{SharedOptions().root}/{name}", path.read_bytes())


def refuse_shared_source() -> SharedSource:
    pytest.fail("the shared files must not be opened")


def refuse_databricks_client(*args: object, **kwargs: object) -> None:
    pytest.fail("a test tried to open a real Databricks client; inject a fake")


@pytest.fixture(autouse=True)
def isolate_databricks(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    for name in [name for name in os.environ if name.startswith("DATABRICKS_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
    monkeypatch.setattr(WorkspaceClient, "__init__", refuse_databricks_client)
    monkeypatch.setattr(Config, "__init__", refuse_databricks_client)


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return create_store(
        StorageOptions(
            root=tmp_path.joinpath("lake"),
            min_free_bytes=0,
            max_stage_bytes=16_777_216,
        )
    )


@pytest.fixture
def flight_partition() -> Partition:
    return Partition(dataset=Dataset.FLIGHTS, year=2023, month=1)


@pytest.fixture
def flight_frame() -> pd.DataFrame:
    frame = pd.DataFrame({field.name: [None] * 3 for field in flight_source_schema()})
    values = {
        "Year": [2023] * 3,
        "Month": [1] * 3,
        "FlightDate": ["2023-01-01"] * 3,
        "Origin": ["ATL", "JFK", "ATL"],
        "Dest": ["JFK", "ATL", "JFK"],
        "CRSDepTime": [0, 2359, 2400],
        "CRSArrTime": [100, 100, 100],
        "Distance": [100.0, None, 200.0],
        "Cancelled": [0.0, 1.0, 0.0],
        "DepDel15": [0.0, None, 1.0],
        "Diverted": [0.0, 0.0, 1.0],
    }
    for name, column in values.items():
        frame[name] = column
    return frame


@pytest.fixture
def flight_pair(flight_frame: pd.DataFrame, flight_partition: Partition) -> BatchPair:
    return prepare_flight_pair(
        flight_frame, flight_partition, 1, pa.array([10, 20, 21], pa.int64())
    )


@pytest.fixture
def published_flights(
    store: Store, flight_partition: Partition, flight_pair: BatchPair
) -> Store:
    store.publish(flight_partition, (flight_pair,), provenance={"source": "fixture"})
    return store


@pytest.fixture
def marketing_frame(flight_frame: pd.DataFrame) -> pd.DataFrame:
    frame = flight_frame.reindex(columns=flight_source_schema(marketing=True).names)
    frame["Marketing_Airline_Network"] = ["DL", "AA", "UA"]
    frame["DOT_ID_Marketing_Airline"] = [19790, 19805, 19977]
    frame["Flight_Number_Marketing_Airline"] = [123, 456, 789]
    frame["Operating_Airline"] = ["9E", "OH", "OO"]
    frame["DOT_ID_Operating_Airline"] = [20363, 20397, 20304]
    frame["IATA_Code_Operating_Airline"] = ["9E", "OH", "OO"]
    frame["Flight_Number_Operating_Airline"] = [11, 22, 33]
    return frame


@pytest.fixture
def shared_folder(tmp_path: Path, marketing_frame: pd.DataFrame) -> SharedFolder:
    folder = SharedFolder(root=tmp_path.joinpath("shared"))
    folder.publish(marketing_frame)
    return folder


@pytest.fixture
def invalid_downloader() -> PayloadDownloader:
    return PayloadDownloader(payload=b"must not be downloaded for a completed batch")


@pytest.fixture
def airport_downloader() -> PayloadDownloader:
    frame = pd.DataFrame(
        {
            "iata_code": ["ATL", "JFK"],
            "icao_code": ["KATL", "KJFK"],
            "name": ["Atlanta", "New York"],
            "type": ["large_airport"] * 2,
            "latitude_deg": [33.6, 40.6],
            "longitude_deg": [-84.4, -73.7],
            "elevation_ft": [1000.0, 13.0],
            "iso_country": ["US"] * 2,
            "iso_region": ["US-GA", "US-NY"],
            "municipality": ["Atlanta", "New York"],
            "scheduled_service": ["yes"] * 2,
        }
    )
    return PayloadDownloader(payload=frame.to_csv(index=False).encode())


@pytest.fixture
def weather_body() -> dict[str, object]:
    times = pd.date_range("2023-01-01", periods=8760, freq="h")
    hourly = {
        name: [1.0] * len(times)
        for name in (
            "temperature_2m",
            "precipitation",
            "rain",
            "snowfall",
            "wind_speed_10m",
            "wind_gusts_10m",
            "visibility",
            "cloud_cover",
        )
    }
    hourly["time"] = times.strftime("%Y-%m-%dT%H:%M").tolist()
    return {
        "hourly": hourly,
        "timezone": "America/New_York",
        "utc_offset_seconds": -18000,
    }


@pytest.fixture
def weather_downloader(weather_body: dict[str, object]) -> PayloadDownloader:
    return PayloadDownloader(payload=json.dumps(weather_body).encode())


@pytest.fixture
def weather_partition() -> Partition:
    return Partition(dataset=Dataset.WEATHER, year=2023, airport="ATL")


@pytest.fixture
def published_weather(
    store: Store, weather_body: dict[str, object], weather_partition: Partition
) -> Store:
    payload = WeatherResponse.model_validate(weather_body)
    pairs = prepare_weather_batches(
        payload, weather_partition, 33.6, -84.4, store.options.batch_rows
    )
    store.publish(weather_partition, pairs, provenance={"source": "fixture"})
    return store

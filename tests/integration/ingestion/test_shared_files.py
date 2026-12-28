"""Reading and listing synthetic months of the shared On-Time files."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from databricks.sdk.errors import NotFound, PermissionDenied
from databricks.sdk.mixins.files import FilesExt
from databricks.sdk.service.files import DirectoryEntry

from flightdelay.databricks.errors import VolumeRequestError
from flightdelay.ingestion.on_time.shared import (
    DownloadingFiles,
    FolderFiles,
    MonthNotPublishedError,
    PeriodRecord,
    SharedFiles,
    SharedFilesMissingError,
    SharedOptions,
    SharedSource,
    VolumeFiles,
    list_published_months,
    read_shared_month,
)
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.errors import DataValidationError, PartitionError
from flightdelay.storage.schemas import flight_source_schema
from flightdelay.storage.util import file_hash

PUBLISHED = Partition(dataset=Dataset.FLIGHTS, year=2024, month=8)
UNPUBLISHED = Partition(dataset=Dataset.FLIGHTS, year=2024, month=9)


def build_table(rows: int = 3) -> pa.Table:
    schema = flight_source_schema(marketing=True)
    columns = {field.name: pa.nulls(rows, field.type) for field in schema}
    columns["Year"] = pa.array([2024] * rows, pa.int64())
    columns["Month"] = pa.array([8] * rows, pa.int64())
    columns["Operating_Airline"] = pa.array(["AA"] * rows, pa.string())
    return pa.table(columns, schema=schema)


@dataclass(slots=True, kw_only=True, frozen=True)
class SharedMonthFolder:
    root: Path
    partition: Partition = PUBLISHED

    @property
    def folder(self) -> Path:
        return self.root.joinpath(
            "on_time",
            f"year={self.partition.year}",
            f"month={self.partition.month:02d}",
        )

    @property
    def data(self) -> Path:
        return self.folder.joinpath("data.parquet")

    @property
    def record(self) -> Path:
        return self.folder.joinpath("record.json")

    @property
    def options(self) -> SharedOptions:
        return SharedOptions(root=str(self.root))

    def read_values(self) -> dict[str, object]:
        return json.loads(self.record.read_text())

    def change_record(self, **changes: object) -> None:
        self.record.write_text(json.dumps(self.read_values() | changes))

    def publish(self, table: pa.Table) -> None:
        self.data.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, self.data, compression="zstd")
        self.record.write_text(
            json.dumps(
                {
                    "period": self.partition.key,
                    "file": "data.parquet",
                    "rows": table.num_rows,
                    "sha256": file_hash(self.data),
                    "url": "https://example.test/2024_8.zip",
                    "downloaded_at": "2024-11-02T14:03:05+00:00",
                    "source_sha256": "0" * 64,
                }
            )
        )


@dataclass(slots=True, kw_only=True)
class FakeClient:
    contents: dict[str, bytes] = field(default_factory=dict)
    changes: list[str] = field(default_factory=list)
    downloads: list[str] = field(default_factory=list)
    failure: Exception | None = None
    download_failure: Exception | None = None

    def list_directory_contents(self, directory_path: str) -> list[DirectoryEntry]:
        if self.failure is not None:
            raise self.failure
        prefix = f"{directory_path}/"
        children = {
            path.removeprefix(prefix).partition("/")
            for path in self.contents
            if path.startswith(prefix)
        }
        if not children:
            raise NotFound("no directory")
        return [
            DirectoryEntry(path=f"{prefix}{name}{slash}", is_directory=bool(slash))
            for name, slash in {(name, slash) for name, slash, _ in children}
        ]

    def download_to(self, file_path: str, destination: str) -> None:
        if self.download_failure is not None:
            raise self.download_failure
        if file_path not in self.contents:
            raise NotFound("no file")
        self.downloads.append(file_path)
        Path(destination).write_bytes(self.contents[file_path])

    def create_directory(self, directory_path: str) -> None:
        self.changes.append(directory_path)

    def upload_from(
        self, file_path: str, source_path: str, *, overwrite: bool | None = None
    ) -> None:
        self.changes.append(file_path)

    def delete(self, file_path: str) -> None:
        self.changes.append(file_path)


@pytest.fixture
def month(tmp_path: Path) -> SharedMonthFolder:
    folder = SharedMonthFolder(root=tmp_path.joinpath("bts"))
    folder.publish(build_table())
    return folder


def mirror_folder(root: Path) -> FakeClient:
    volume = SharedOptions().root
    return FakeClient(
        contents={
            f"{volume}/{path.relative_to(root).as_posix()}": path.read_bytes()
            for path in root.rglob("*")
            if path.is_file()
        }
    )


@pytest.fixture
def client(month: SharedMonthFolder) -> FakeClient:
    return mirror_folder(month.root)


@pytest.fixture
def history(month: SharedMonthFolder) -> SharedMonthFolder:
    for year, number in ((2025, 1), (2024, 10), (2024, 2), (2023, 12)):
        partition = Partition(dataset=Dataset.FLIGHTS, year=year, month=number)
        SharedMonthFolder(root=month.root, partition=partition).publish(build_table())
    unrecorded = SharedMonthFolder(root=month.root, partition=UNPUBLISHED)
    unrecorded.publish(build_table())
    unrecorded.record.unlink()
    return month


@pytest.fixture
def history_client(history: SharedMonthFolder) -> FakeClient:
    return mirror_folder(history.root)


class TestReading:
    def test_folder_month_has_the_columns_and_record(
        self, month: SharedMonthFolder
    ) -> None:
        result = read_shared_month(FolderFiles(), PUBLISHED, month.options)

        assert result.table.num_columns == 119
        assert result.table.equals(build_table())
        assert result.record == PeriodRecord.model_validate(month.read_values())

    def test_client_month_is_read_without_changes(self, client: FakeClient) -> None:
        result = read_shared_month(VolumeFiles(client=client), PUBLISHED)

        assert result.table.equals(build_table())
        assert result.record.rows == 3
        assert client.changes == []

    def test_implementations_satisfy_the_protocols(self, client: FakeClient) -> None:
        assert isinstance(FolderFiles(), SharedFiles)
        assert isinstance(VolumeFiles(client=client), SharedFiles)
        assert issubclass(FilesExt, DownloadingFiles)

    def test_impossible_month_is_refused(self, month: SharedMonthFolder) -> None:
        partition = Partition(dataset=Dataset.FLIGHTS, year=2024, month=13)

        with pytest.raises(PartitionError):
            read_shared_month(FolderFiles(), partition, month.options)


class TestAbsence:
    def test_unpublished_month_in_a_folder(self, month: SharedMonthFolder) -> None:
        with pytest.raises(MonthNotPublishedError) as caught:
            read_shared_month(FolderFiles(), UNPUBLISHED, month.options)

        assert caught.value.period == "2024-09"

    def test_unpublished_month_through_a_client(self, client: FakeClient) -> None:
        with pytest.raises(MonthNotPublishedError):
            read_shared_month(VolumeFiles(client=client), UNPUBLISHED)

    @pytest.mark.parametrize("name", ["", "absent"])
    def test_missing_folder(self, tmp_path: Path, name: str) -> None:
        options = SharedOptions(root=str(tmp_path.joinpath(name)))

        with pytest.raises(SharedFilesMissingError):
            read_shared_month(FolderFiles(), PUBLISHED, options)

    def test_missing_volume(self) -> None:
        with pytest.raises(SharedFilesMissingError):
            read_shared_month(VolumeFiles(client=FakeClient()), PUBLISHED)

    def test_failed_download_is_a_volume_error(self, client: FakeClient) -> None:
        client.download_failure = PermissionDenied("denied")

        with pytest.raises(VolumeRequestError):
            read_shared_month(VolumeFiles(client=client), PUBLISHED)

    def test_refused_listing_is_not_an_absence(self, client: FakeClient) -> None:
        client.failure = PermissionDenied("denied")

        with pytest.raises(VolumeRequestError):
            read_shared_month(VolumeFiles(client=client), PUBLISHED)


class TestRefusal:
    @pytest.mark.parametrize(
        ("changes", "reason"),
        [
            pytest.param({"sha256": "0" * 64}, "checksum", id="checksum"),
            pytest.param({"rows": 4}, "row count", id="rows"),
            pytest.param({"period": "2024-07"}, "describes", id="period"),
            pytest.param({"file": "other.parquet"}, "names", id="file"),
            pytest.param({"rows": "many"}, "unreadable", id="record"),
        ],
    )
    def test_record_disagreement(
        self, month: SharedMonthFolder, changes: dict[str, object], reason: str
    ) -> None:
        month.change_record(**changes)

        with pytest.raises(DataValidationError, match=reason):
            read_shared_month(FolderFiles(), PUBLISHED, month.options)

    @pytest.mark.parametrize(
        "table",
        [
            pytest.param(build_table().drop_columns(["Duplicate"]), id="missing"),
            pytest.param(build_table().append_column("Extra", pa.nulls(3)), id="extra"),
            pytest.param(
                build_table().set_column(0, "Year", pa.nulls(3, pa.int32())), id="type"
            ),
        ],
    )
    def test_wrong_columns(self, month: SharedMonthFolder, table: pa.Table) -> None:
        month.publish(table)

        with pytest.raises(DataValidationError, match="columns or types"):
            read_shared_month(FolderFiles(), PUBLISHED, month.options)

    def test_absent_data_file(self, month: SharedMonthFolder) -> None:
        month.data.unlink()

        with pytest.raises(DataValidationError, match="absent"):
            read_shared_month(FolderFiles(), PUBLISHED, month.options)

    def test_data_file_that_is_not_parquet(self, month: SharedMonthFolder) -> None:
        month.data.write_bytes(b"not parquet")
        month.change_record(sha256=file_hash(month.data))

        with pytest.raises(DataValidationError, match="unreadable"):
            read_shared_month(FolderFiles(), PUBLISHED, month.options)


class TestListing:
    expected = ["2024-02", "2024-08", "2024-10", "2025-01"]

    def test_folder_months_in_calendar_order(self, history: SharedMonthFolder) -> None:
        source = SharedSource(files=FolderFiles(), options=history.options)

        records = source.list_months(2024)

        assert [record.period for record in records] == self.expected
        assert records[1] == PeriodRecord.model_validate(history.read_values())
        assert records[1].sha256 == file_hash(history.data)

    def test_client_listing_downloads_only_records(
        self, history_client: FakeClient
    ) -> None:
        records = list_published_months(VolumeFiles(client=history_client), 2024)

        assert [record.period for record in records] == self.expected
        assert len(history_client.downloads) == len(self.expected)
        assert all(path.endswith("/record.json") for path in history_client.downloads)
        assert history_client.changes == []

    def test_no_month_from_a_later_year(self, month: SharedMonthFolder) -> None:
        assert list_published_months(FolderFiles(), 2025, month.options) == ()

    @pytest.mark.parametrize("name", ["", "absent"])
    def test_missing_folder(self, tmp_path: Path, name: str) -> None:
        options = SharedOptions(root=str(tmp_path.joinpath(name)))

        with pytest.raises(SharedFilesMissingError):
            list_published_months(FolderFiles(), 2024, options)

    def test_missing_volume(self) -> None:
        with pytest.raises(SharedFilesMissingError):
            list_published_months(VolumeFiles(client=FakeClient()), 2024)

    @pytest.mark.parametrize(
        ("changes", "reason"),
        [
            pytest.param({"period": "2024-07"}, "describes", id="period"),
            pytest.param({"rows": "many"}, "unreadable", id="record"),
        ],
    )
    def test_bad_record(
        self, month: SharedMonthFolder, changes: dict[str, object], reason: str
    ) -> None:
        month.change_record(**changes)

        with pytest.raises(DataValidationError, match=reason):
            list_published_months(FolderFiles(), 2024, month.options)

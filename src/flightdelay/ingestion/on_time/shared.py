"""Read one month of the shared On-Time files without changing them."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, runtime_checkable

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, ValidationError

from flightdelay.databricks.errors import VolumeAction
from flightdelay.databricks.services import (
    ListingFiles,
    list_entries,
    translate_failures,
)
from flightdelay.databricks.settings import create_client
from flightdelay.storage.domain import Partition
from flightdelay.storage.errors import DataValidationError
from flightdelay.storage.policy import find_partition_violation
from flightdelay.storage.schemas import flight_source_schema
from flightdelay.storage.util import file_hash


class MonthNotPublishedError(Exception):
    def __init__(self, *, period: str) -> None:
        super().__init__(f"shared On-Time month {period} is not published yet")
        self.period = period


class SharedFilesMissingError(Exception):
    def __init__(self, *, path: str) -> None:
        super().__init__(f"shared On-Time files are missing at {path}")
        self.path = path


@dataclass(slots=True, kw_only=True, frozen=True)
class SharedOptions:
    root: str = "/Volumes/workspace/raw/bts"
    months_folder: str = "on_time"
    record_name: str = "record.json"
    data_name: str = "data.parquet"

    @property
    def months_path(self) -> str:
        return f"{self.root}/{self.months_folder}"


class PeriodRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    period: str
    file: str
    rows: int
    sha256: str
    url: str
    downloaded_at: str
    source_sha256: str


@dataclass(slots=True, kw_only=True, frozen=True)
class SharedMonth:
    table: pa.Table
    record: PeriodRecord
    path: str


@runtime_checkable
class SharedFiles(Protocol):
    def list_names(self, folder: str) -> frozenset[str]: ...

    def fetch(self, path: str, staging: Path) -> Path: ...


@dataclass(slots=True, kw_only=True, frozen=True)
class FolderFiles:
    def list_names(self, folder: str) -> frozenset[str]:
        path = Path(folder)
        if not path.is_dir():
            return frozenset()
        return frozenset(entry.name for entry in path.iterdir())

    def fetch(self, path: str, staging: Path) -> Path:
        return Path(path)


@runtime_checkable
class DownloadingFiles(ListingFiles, Protocol):
    def download_to(self, file_path: str, destination: str) -> object: ...


@dataclass(slots=True, kw_only=True, frozen=True)
class VolumeFiles:
    client: DownloadingFiles

    def list_names(self, folder: str) -> frozenset[str]:
        entries = list_entries(self.client, folder, absent_is_empty=True)
        return frozenset(
            (entry.path or "").rstrip("/").rpartition("/")[2] for entry in entries
        )

    def fetch(self, path: str, staging: Path) -> Path:
        target = staging.joinpath(path.rpartition("/")[2])
        with translate_failures(VolumeAction.DOWNLOAD, path):
            self.client.download_to(path, str(target))
        return target


def reject_month(period: str, reason: str) -> DataValidationError:
    return DataValidationError(dataset="flights", reason=f"shared {period}: {reason}")


def read_record(path: Path, period: str, options: SharedOptions) -> PeriodRecord:
    try:
        record = PeriodRecord.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as err:
        raise reject_month(period, f"unreadable {options.record_name}") from err
    if record.period != period:
        raise reject_month(period, f"{options.record_name} describes {record.period}")
    if record.file != options.data_name:
        raise reject_month(period, f"{options.record_name} names {record.file}")
    return record


def read_table(path: Path, record: PeriodRecord) -> pa.Table:
    if file_hash(path) != record.sha256:
        raise reject_month(record.period, f"{record.file} checksum differs")
    try:
        with pq.ParquetFile(path) as parquet:
            table = parquet.read()
    except (OSError, pa.ArrowException) as err:
        raise reject_month(record.period, f"unreadable {record.file}") from err
    if table.num_rows != record.rows:
        raise reject_month(record.period, f"{record.file} row count differs")
    if not table.schema.equals(
        flight_source_schema(marketing=True), check_metadata=False
    ):
        raise reject_month(record.period, f"{record.file} columns or types differ")
    return table


def read_shared_month(
    files: SharedFiles, partition: Partition, options: SharedOptions | None = None
) -> SharedMonth:
    settings = options if options is not None else SharedOptions()
    if error := find_partition_violation(partition):
        raise error
    folder = f"{settings.months_path}/year={partition.year}/month={partition.month:02d}"
    names = files.list_names(folder)
    if settings.record_name not in names:
        if settings.months_folder not in files.list_names(settings.root):
            raise SharedFilesMissingError(path=settings.months_path)
        raise MonthNotPublishedError(period=partition.key)
    with TemporaryDirectory() as staging:
        record_path = files.fetch(f"{folder}/{settings.record_name}", Path(staging))
        record = read_record(record_path, partition.key, settings)
        if settings.data_name not in names:
            raise reject_month(partition.key, f"{settings.data_name} is absent")
        data_path = files.fetch(f"{folder}/{settings.data_name}", Path(staging))
        table = read_table(data_path, record)
    return SharedMonth(
        table=table, record=record, path=f"{folder}/{settings.data_name}"
    )


@dataclass(slots=True, kw_only=True, frozen=True)
class SharedSource:
    files: SharedFiles
    options: SharedOptions = field(default_factory=SharedOptions)

    def read_month(self, partition: Partition) -> SharedMonth:
        return read_shared_month(self.files, partition, self.options)


type SharedOpener = Callable[[], SharedSource]


def open_shared_source(shared_root: Path | None) -> SharedSource:
    if shared_root is None:
        return SharedSource(files=VolumeFiles(client=create_client().files))
    options = SharedOptions(root=str(shared_root))
    return SharedSource(files=FolderFiles(), options=options)

from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

import pandas as pd
import pytest
from conftest import FakeStateClient, SharedFolder

from flightdelay.ingestion.common.run import Month, RunReport
from flightdelay.ingestion.on_time.backfill import collect_missing_flights
from flightdelay.ingestion.on_time.shared import (
    SharedOpener,
    SharedSource,
    VolumeFiles,
)
from flightdelay.storage.store import Store

JANUARY = Month(year=2023, month=1)
FEBRUARY = Month(year=2023, month=2)
MARCH = Month(year=2023, month=3)
QUARTER = (JANUARY, FEBRUARY, MARCH)
LABELS = ("flights/2023-01", "flights/2023-02", "flights/2023-03")


@dataclass(slots=True, kw_only=True, frozen=True)
class RecordingFiles:
    requested: list[str] = field(default_factory=list)
    outcomes: dict[str, BaseException] = field(default_factory=dict)

    def list_names(self, folder: str) -> frozenset[str]:
        month = folder.rpartition("/")[2]
        self.requested.append(month)
        if error := self.outcomes.get(month):
            raise error
        return frozenset(path.name for path in Path(folder).glob("*"))

    def fetch(self, path: str, staging: Path) -> Path:
        return Path(path)


@dataclass(slots=True, kw_only=True, frozen=True)
class RecordingSource:
    folder: SharedFolder
    files: RecordingFiles = field(default_factory=RecordingFiles)

    def open(self) -> SharedSource:
        return SharedSource(files=self.files, options=self.folder.options)


@pytest.fixture
def quarter(shared_folder: SharedFolder, marketing_frame: pd.DataFrame) -> SharedFolder:
    for month in QUARTER:
        shared_folder.publish(marketing_frame, month.year, month.month)
    return shared_folder


@pytest.fixture
def source(quarter: SharedFolder) -> RecordingSource:
    return RecordingSource(folder=quarter)


def failing_source(quarter: SharedFolder, error: BaseException) -> RecordingSource:
    files = RecordingFiles(outcomes={"month=02": error})
    return RecordingSource(folder=quarter, files=files)


def month_file(folder: SharedFolder, month: Month, name: str) -> Path:
    return Path(folder.options.months_path).joinpath(
        f"year={month.year}", f"month={month.month:02d}", name
    )


class TestCollectMissingFlights:
    def test_collects_every_missing_month(
        self, store: Store, source: RecordingSource
    ) -> None:
        report = collect_missing_flights(store, source.open, QUARTER)
        assert report == RunReport(collected=LABELS)
        assert source.files.requested == ["month=01", "month=02", "month=03"]

    @pytest.fixture
    def stored_february(self, store: Store, quarter: SharedFolder) -> Store:
        collect_missing_flights(store, quarter.open, (FEBRUARY,))
        return store

    def test_stored_month_is_not_requested(
        self, stored_february: Store, source: RecordingSource
    ) -> None:
        report = collect_missing_flights(stored_february, source.open, QUARTER)
        assert report.already_complete == ("flights/2023-02",)
        assert report.collected == ("flights/2023-01", "flights/2023-03")
        assert source.files.requested == ["month=01", "month=03"]

    @pytest.fixture
    def unpublished(self, quarter: SharedFolder) -> SharedFolder:
        month_file(quarter, FEBRUARY, "record.json").unlink()
        return quarter

    def test_unpublished_month_is_reported_and_later_months_are_tried(
        self, store: Store, unpublished: SharedFolder
    ) -> None:
        report = collect_missing_flights(store, unpublished.open, QUARTER)
        assert report.not_published == ("flights/2023-02",)
        assert report.collected == ("flights/2023-01", "flights/2023-03")
        assert not report.has_failures

    @pytest.fixture(
        params=[
            pytest.param("folder", id="folder"),
            pytest.param("volume", id="volume"),
        ]
    )
    def missing_files(
        self, request: pytest.FixtureRequest, tmp_path: Path
    ) -> SharedOpener:
        volume = VolumeFiles(client=FakeStateClient())
        sources = {
            "folder": SharedFolder(root=tmp_path.joinpath("absent")).open,
            "volume": partial(SharedSource, files=volume),
        }
        return sources[request.param]

    def test_missing_shared_files_are_failures(
        self, store: Store, missing_files: SharedOpener
    ) -> None:
        report = collect_missing_flights(store, missing_files, QUARTER)
        assert tuple(failure.label for failure in report.failed) == LABELS
        assert report.failed[0].reason.startswith("SharedFilesMissingError")
        assert report.not_published == ()

    @pytest.mark.parametrize(
        ("error", "reason"),
        [
            pytest.param(PermissionError("denied"), "PermissionError", id="refused"),
            pytest.param(OSError("disk full"), "OSError: disk full", id="disk"),
        ],
    )
    def test_failed_month_is_reported_and_later_months_are_collected(
        self, store: Store, quarter: SharedFolder, error: OSError, reason: str
    ) -> None:
        source = failing_source(quarter, error)
        report = collect_missing_flights(store, source.open, QUARTER)
        assert report.collected == ("flights/2023-01", "flights/2023-03")
        assert [failure.label for failure in report.failed] == ["flights/2023-02"]
        assert report.failed[0].reason.startswith(reason)

    @pytest.fixture
    def damaged(self, quarter: SharedFolder) -> SharedFolder:
        month_file(quarter, FEBRUARY, "data.parquet").write_bytes(b"damaged")
        return quarter

    def test_invalid_data_is_reported_as_failed(
        self, store: Store, damaged: SharedFolder
    ) -> None:
        report = collect_missing_flights(store, damaged.open, QUARTER)
        assert report.collected == ("flights/2023-01", "flights/2023-03")
        assert report.failed[0].reason.startswith("DataValidationError")

    def test_year_outside_the_table_is_a_failure(
        self, store: Store, source: RecordingSource
    ) -> None:
        month = Month(year=2022, month=12)
        report = collect_missing_flights(store, source.open, (month,))
        assert report.failed[0].reason.startswith("UnknownReportingYearError")
        assert source.files.requested == []
        assert store.manifest.records() == ()

    @pytest.fixture
    def guarded_store(self, store: Store) -> Store:
        return replace(store, options=replace(store.options, max_stage_bytes=1))

    def test_size_guard_is_reported_for_every_month(
        self, guarded_store: Store, source: RecordingSource
    ) -> None:
        report = collect_missing_flights(guarded_store, source.open, QUARTER)
        assert tuple(failure.label for failure in report.failed) == LABELS
        assert all(
            failure.reason.startswith("StorageSpaceError") for failure in report.failed
        )

    @pytest.fixture
    def interrupted_store(self, store: Store, quarter: SharedFolder) -> Store:
        source = failing_source(quarter, KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            collect_missing_flights(store, source.open, QUARTER)
        return store

    def test_rerun_requests_only_unfinished_months(
        self, interrupted_store: Store, source: RecordingSource
    ) -> None:
        report = collect_missing_flights(interrupted_store, source.open, QUARTER)
        assert report.already_complete == ("flights/2023-01",)
        assert report.collected == ("flights/2023-02", "flights/2023-03")
        assert source.files.requested == ["month=02", "month=03"]

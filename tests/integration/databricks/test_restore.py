"""Restoring the stored state from a fake state folder into a second store."""

import logging
import shutil
from collections import namedtuple
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from conftest import FakeStateClient
from databricks.sdk.errors import PermissionDenied

from flightdelay.databricks.errors import VolumeAction, VolumeRequestError
from flightdelay.databricks.restore import (
    NoStoredStateError,
    StateCopy,
    TransferOptions,
    get_state_path,
    restore_state,
)
from flightdelay.databricks.state import StateOptions, StateVersion, add_state
from flightdelay.ingestion.weather.schemas import WeatherResponse
from flightdelay.ingestion.weather.transforms import prepare_weather_batches
from flightdelay.storage.domain import BatchPair, Dataset, Partition
from flightdelay.storage.errors import IntegrityError, StorageSpaceError
from flightdelay.storage.schemas import FileInfo, PartitionRecord
from flightdelay.storage.store import Store, create_store

HOST = "https://secret-workspace.cloud.databricks.com"
ONE_AT_A_TIME = TransferOptions(workers=1)
DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])


@dataclass(slots=True, kw_only=True, frozen=True)
class Stored:
    client: FakeStateClient
    records: tuple[PartitionRecord, ...]

    @property
    def files(self) -> tuple[FileInfo, ...]:
        return tuple(
            info for record in self.records for info in (record.raw, record.cleaned)
        )

    @property
    def kept_records(self) -> tuple[PartitionRecord, ...]:
        return tuple(
            record for record in self.records if record.dataset != Dataset.FLIGHTS
        )

    @property
    def paths(self) -> list[str]:
        return [get_state_path(info, StateOptions()) for info in self.files]

    @property
    def downloaded_data(self) -> list[str]:
        return [
            path
            for path in self.client.called_paths(VolumeAction.DOWNLOAD)
            if path.endswith(".parquet")
        ]


def list_files(root: Path) -> set[Path]:
    return {path for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def stored(
    state_client: FakeStateClient, published_flights: Store, published_weather: Store
) -> Stored:
    records = published_weather.manifest.records()
    result = Stored(client=state_client, records=records)
    for info, path in zip(result.files, result.paths, strict=True):
        state_client.add_file(
            path, published_weather.resolve(info.relative_path).read_bytes()
        )
    add_state(state_client, records, after=None)
    state_client.calls.clear()
    return result


@pytest.fixture
def target_store(store: Store, tmp_path: Path) -> Store:
    return create_store(replace(store.options, root=tmp_path.joinpath("restored")))


class TestRestore:
    def test_state_path_lies_beside_the_manifests(self, stored: Stored) -> None:
        info = stored.files[0]

        assert get_state_path(info, StateOptions(root="/state")) == (
            f"/state/{info.relative_path}"
        )

    def test_empty_folder_gets_every_partition_without_data_files(
        self,
        stored: Stored,
        target_store: Store,
        flight_partition: Partition,
        weather_partition: Partition,
    ) -> None:
        result = restore_state(target_store, stored.client)
        restored = replace(target_store, remote=result.remote)

        assert result.version == StateVersion(number=1, records=stored.kept_records)
        assert not restored.is_complete(flight_partition)
        assert restored.is_complete(weather_partition)
        assert restored.manifest.records() == stored.kept_records
        assert stored.downloaded_data == []
        assert list_files(restored.options.root.joinpath("raw")) == set()

    @pytest.fixture
    def flights_gone(self, stored: Stored) -> None:
        for path in stored.paths:
            if "/flights/" in path:
                del stored.client.contents[path]

    @pytest.mark.usefixtures("flights_gone")
    def test_listed_flights_are_neither_adopted_nor_downloaded(
        self, stored: Stored, target_store: Store, flight_partition: Partition
    ) -> None:
        result = restore_state(target_store, stored.client)

        result.remote.fetch(result.version.records)

        assert target_store.manifest.get(flight_partition) is None
        assert stored.downloaded_data == [
            path for path in stored.paths if "/weather/" in path
        ]

    def test_fetch_downloads_only_the_requested_partition_once(
        self, stored: Stored, target_store: Store
    ) -> None:
        remote = restore_state(target_store, stored.client).remote
        wanted = stored.records[:1]

        remote.fetch(wanted)
        remote.fetch(wanted)

        assert sorted(stored.downloaded_data) == sorted(stored.paths[:2])
        assert list(target_store.options.root.joinpath(".staging").iterdir()) == []

    def test_progress_is_logged(
        self, stored: Stored, target_store: Store, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO, logger="flightdelay.databricks.restore")
        remote = restore_state(target_store, stored.client).remote
        caplog.clear()

        replace(remote, transfer=TransferOptions(progress_interval=2)).fetch(
            stored.records
        )

        messages = [record.getMessage() for record in caplog.records]
        assert messages[0].startswith("fetching 4 stored files, ")
        assert messages[1:] == ["downloaded 2 of 4 files", "downloaded 4 of 4 files"]


class TestRefused:
    def test_no_stored_state_is_its_own_error(
        self, state_client: FakeStateClient, target_store: Store
    ) -> None:
        with pytest.raises(NoStoredStateError, match="no stored state was found"):
            restore_state(target_store, state_client)

    @pytest.fixture
    def remote(self, stored: Stored, target_store: Store) -> StateCopy:
        copy = restore_state(target_store, stored.client).remote
        return replace(copy, transfer=ONE_AT_A_TIME)

    @pytest.fixture
    def failing_path(self, stored: Stored) -> str:
        path = stored.paths[1]
        stored.client.failures[path] = PermissionDenied(HOST)
        return path

    def test_failed_download_is_reported(
        self,
        stored: Stored,
        target_store: Store,
        remote: StateCopy,
        failing_path: str,
    ) -> None:
        with pytest.raises(VolumeRequestError) as caught:
            remote.fetch(stored.records)

        assert caught.value.action == VolumeAction.DOWNLOAD
        assert caught.value.path == failing_path
        assert HOST not in str(caught.value)
        assert stored.downloaded_data == stored.paths[:2]
        assert list(target_store.options.root.joinpath(".staging").iterdir()) == []

    def test_next_fetch_reuses_the_placed_files(
        self, stored: Stored, remote: StateCopy, failing_path: str
    ) -> None:
        with pytest.raises(VolumeRequestError):
            remote.fetch(stored.records)
        del stored.client.failures[failing_path]
        stored.client.calls.clear()

        remote.fetch(stored.records)

        assert sorted(stored.downloaded_data) == sorted(stored.paths[1:])

    @pytest.fixture
    def damaged(self, stored: Stored) -> Stored:
        path = stored.paths[0]
        stored.client.add_file(path, bytes(len(stored.client.contents[path])))
        return stored

    def test_damaged_file_is_refused(self, damaged: Stored, remote: StateCopy) -> None:
        with pytest.raises(IntegrityError, match="checksum mismatch"):
            remote.fetch(damaged.records)

        assert damaged.downloaded_data == damaged.paths[:1]

    @pytest.fixture
    def nearly_full_disk(self, monkeypatch: pytest.MonkeyPatch, stored: Stored) -> None:
        free = sum(info.size_bytes for info in stored.files) - 1
        usage = DiskUsage(total=free, used=0, free=free)

        def report_usage(path: Path) -> object:
            return usage

        monkeypatch.setattr(shutil, "disk_usage", report_usage)

    @pytest.mark.usefixtures("nearly_full_disk")
    def test_too_little_space_stops_before_any_download(
        self, stored: Stored, remote: StateCopy
    ) -> None:
        with pytest.raises(StorageSpaceError):
            remote.fetch(stored.records)

        assert stored.downloaded_data == []


class TestMerge:
    @pytest.fixture
    def local_flights(
        self,
        target_store: Store,
        flight_partition: Partition,
        flight_pair: BatchPair,
    ) -> PartitionRecord:
        return target_store.publish(
            flight_partition, (flight_pair,), provenance={"source": "local"}
        )

    @pytest.fixture
    def local_weather(
        self, target_store: Store, weather_body: dict[str, object]
    ) -> PartitionRecord:
        partition = Partition(dataset=Dataset.WEATHER, year=2023, airport="JFK")
        pairs = prepare_weather_batches(
            WeatherResponse.model_validate(weather_body),
            partition,
            40.6,
            -73.7,
            target_store.options.batch_rows,
        )
        return target_store.publish(partition, pairs, provenance={"source": "local"})

    def test_stored_version_wins_and_no_local_file_is_deleted(
        self,
        local_flights: PartitionRecord,
        local_weather: PartitionRecord,
        target_store: Store,
        stored: Stored,
        flight_partition: Partition,
    ) -> None:
        local_files = list_files(target_store.options.root.joinpath("raw"))
        local_files |= list_files(target_store.options.root.joinpath("cleaned"))

        restore_state(target_store, stored.client)

        assert target_store.manifest.records() == (
            local_flights,
            *stored.kept_records,
            local_weather,
        )
        assert target_store.manifest.get(flight_partition) == local_flights
        assert len(local_files) == 4
        assert all(path.is_file() for path in local_files)

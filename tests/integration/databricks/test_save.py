"""Saving a store as the next state in a fake state folder."""

import logging
import os
from dataclasses import dataclass, field

import pandas as pd
import pyarrow as pa
import pytest
from conftest import FakeStateClient
from databricks.sdk.errors import DatabricksError, PermissionDenied

from flightdelay.databricks.errors import (
    NewerStateError,
    VolumeAction,
    VolumeMismatchError,
    VolumeRequestError,
)
from flightdelay.databricks.restore import TransferOptions, get_state_path
from flightdelay.databricks.save import DamagedStateError, SaveResult, save_state
from flightdelay.databricks.state import (
    StateOptions,
    StateVersion,
    add_state,
    read_latest_state,
)
from flightdelay.ingestion.on_time.transforms import prepare_flight_pair
from flightdelay.ingestion.weather.schemas import WeatherResponse
from flightdelay.ingestion.weather.transforms import prepare_weather_batches
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.errors import IntegrityError
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store

HOST = "https://secret-workspace.cloud.databricks.com"
MANIFESTS = StateOptions().manifests_path
FIRST = f"{MANIFESTS}/00000001.json"
SECOND = f"{MANIFESTS}/00000002.json"
ONE_AT_A_TIME = TransferOptions(workers=1)


@dataclass(slots=True, kw_only=True)
class FaultyStateClient(FakeStateClient):
    shortened: set[str] = field(default_factory=set)
    rival: dict[str, bytes] = field(default_factory=dict)
    refusal: Exception | None = None
    listing_lost: bool = False

    def upload_from(
        self, file_path: str, source_path: str, *, overwrite: bool | None = None
    ) -> None:
        if file_path.startswith(MANIFESTS) and self.refusal is not None:
            self.record_call(VolumeAction.UPLOAD, file_path)
            for path, content in self.rival.items():
                self.add_file(path, content)
            if self.listing_lost:
                self.failures[MANIFESTS] = PermissionDenied(HOST)
            raise self.refusal
        FakeStateClient.upload_from(self, file_path, source_path, overwrite=overwrite)
        if file_path in self.shortened:
            self.contents[file_path] = self.contents[file_path][:-1]


@pytest.fixture
def state_client() -> FaultyStateClient:
    return FaultyStateClient()


def list_paths(records: tuple[PartitionRecord, ...]) -> list[str]:
    return sorted(
        get_state_path(info, StateOptions())
        for record in records
        for info in (record.raw, record.cleaned)
    )


def uploaded_data(client: FakeStateClient) -> list[str]:
    return sorted(
        path
        for path in client.called_paths(VolumeAction.UPLOAD)
        if path.endswith(".parquet")
    )


@pytest.fixture
def filled_store(published_flights: Store, published_weather: Store) -> Store:
    return published_weather


def list_kept_records(store: Store) -> tuple[PartitionRecord, ...]:
    return tuple(
        record
        for record in store.manifest.records()
        if record.dataset != Dataset.FLIGHTS
    )


@pytest.fixture
def records(filled_store: Store) -> tuple[PartitionRecord, ...]:
    return list_kept_records(filled_store)


@pytest.fixture
def saved(filled_store: Store, state_client: FaultyStateClient) -> StateVersion:
    version = save_state(filled_store, state_client, after=None).version
    state_client.calls.clear()
    return version


@pytest.fixture
def added_record(
    saved: StateVersion, filled_store: Store, weather_body: dict[str, object]
) -> PartitionRecord:
    partition = Partition(dataset=Dataset.WEATHER, year=2023, airport="JFK")
    pairs = prepare_weather_batches(
        WeatherResponse.model_validate(weather_body),
        partition,
        40.6,
        -73.7,
        filled_store.options.batch_rows,
    )
    return filled_store.publish(partition, pairs, provenance={"source": "added"})


@pytest.fixture
def added_paths(added_record: PartitionRecord) -> list[str]:
    return list_paths((added_record,))


class TestSave:
    def test_first_save_stores_every_file_then_the_manifest(
        self,
        filled_store: Store,
        state_client: FaultyStateClient,
        records: tuple[PartitionRecord, ...],
    ) -> None:
        result = save_state(filled_store, state_client, after=None)

        assert result == SaveResult(
            version=StateVersion(number=1, records=records),
            uploaded=2,
            already_present=0,
            added=True,
        )
        assert read_latest_state(state_client) == result.version
        assert uploaded_data(state_client) == list_paths(records)
        for record in records:
            for info in (record.raw, record.cleaned):
                stored = state_client.contents[get_state_path(info, StateOptions())]
                assert stored == filled_store.resolve(info.relative_path).read_bytes()

    def test_manifest_is_added_only_after_a_second_listing(
        self, filled_store: Store, state_client: FaultyStateClient
    ) -> None:
        save_state(filled_store, state_client, after=None)

        actions = [action for action, path in state_client.calls]
        manifest = state_client.calls.index((VolumeAction.UPLOAD, FIRST))
        last_data = max(
            index
            for index, (action, path) in enumerate(state_client.calls)
            if action == VolumeAction.UPLOAD and path.endswith(".parquet")
        )
        assert actions[last_data + 1 : manifest].count(VolumeAction.LIST) == 2

    def test_folders_are_created_before_their_uploads(
        self, filled_store: Store, state_client: FaultyStateClient
    ) -> None:
        save_state(filled_store, state_client, after=None)

        for path in uploaded_data(state_client):
            folder = path.rpartition("/")[0]
            created = state_client.calls.index((VolumeAction.CREATE_DIRECTORY, folder))
            assert created < state_client.calls.index((VolumeAction.UPLOAD, path))

    def test_only_files_the_state_lacks_are_uploaded(
        self,
        filled_store: Store,
        state_client: FaultyStateClient,
        saved: StateVersion,
        added_paths: list[str],
    ) -> None:
        result = save_state(filled_store, state_client, after=saved)

        assert (result.version.number, result.uploaded, result.already_present) == (
            2,
            2,
            2,
        )
        assert uploaded_data(state_client) == added_paths

    def test_named_file_that_is_gone_is_sent_again(
        self,
        filled_store: Store,
        state_client: FaultyStateClient,
        saved: StateVersion,
        added_paths: list[str],
    ) -> None:
        gone = list_paths(saved.records)[0]
        del state_client.contents[gone]

        save_state(filled_store, state_client, after=saved)

        assert uploaded_data(state_client) == sorted([gone, *added_paths])

    def test_nothing_new_adds_nothing(
        self,
        filled_store: Store,
        state_client: FaultyStateClient,
        saved: StateVersion,
    ) -> None:
        before = dict(state_client.contents)

        result = save_state(filled_store, state_client, after=saved)

        assert result == SaveResult(
            version=saved, uploaded=0, already_present=2, added=False
        )
        assert state_client.calls == [(VolumeAction.LIST, MANIFESTS)]
        assert state_client.contents == before

    def test_progress_is_logged(
        self,
        filled_store: Store,
        state_client: FaultyStateClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.INFO, logger="flightdelay.databricks.save")

        save_state(
            filled_store,
            state_client,
            after=None,
            transfer=TransferOptions(progress_interval=1),
        )

        messages = [record.getMessage() for record in caplog.records]
        assert messages[0].startswith("saving state 1: 2 files, ")
        assert messages[0].endswith(" MB to upload")
        assert messages[1:] == [
            "uploaded 1 of 2 files",
            "uploaded 2 of 2 files",
            "saved state 1: 2 files uploaded, 0 already present",
        ]


class TestFlightsLeftOut:
    @pytest.fixture
    def flight_record(
        self, filled_store: Store, flight_partition: Partition
    ) -> PartitionRecord:
        record = filled_store.manifest.get(flight_partition)
        assert record is not None
        return record

    @pytest.fixture(params=["missing", "modified"])
    def unusable_flight_file(
        self,
        request: pytest.FixtureRequest,
        filled_store: Store,
        flight_record: PartitionRecord,
    ) -> None:
        path = filled_store.resolve(flight_record.raw.relative_path)
        if request.param == "missing":
            path.unlink()
            return
        os.utime(path, ns=(0, 0))

    @pytest.fixture
    def new_flight_month(self, filled_store: Store, flight_frame: pd.DataFrame) -> None:
        partition = Partition(dataset=Dataset.FLIGHTS, year=2023, month=2)
        frame = flight_frame.assign(Month=2, FlightDate="2023-02-01")
        pair = prepare_flight_pair(frame, partition, 1, pa.array([30, 31, 32]))
        filled_store.publish(partition, (pair,), provenance={"source": "new"})

    def test_no_flight_file_or_record_is_saved(
        self,
        filled_store: Store,
        state_client: FaultyStateClient,
        flight_record: PartitionRecord,
    ) -> None:
        save_state(filled_store, state_client, after=None)

        version = read_latest_state(state_client)
        assert version is not None
        assert [record.dataset for record in version.records] == [Dataset.WEATHER]
        uploads = state_client.called_paths(VolumeAction.UPLOAD)
        assert [path for path in uploads if "/flights/" in path] == []
        assert b"flights" not in state_client.contents[FIRST]

    @pytest.mark.usefixtures("unusable_flight_file")
    def test_unusable_flight_file_does_not_stop_a_save(
        self, filled_store: Store, state_client: FaultyStateClient
    ) -> None:
        result = save_state(filled_store, state_client, after=None)

        assert (result.uploaded, result.added) == (2, True)

    @pytest.mark.usefixtures("new_flight_month")
    def test_only_new_flights_add_no_state(
        self,
        filled_store: Store,
        state_client: FaultyStateClient,
        saved: StateVersion,
    ) -> None:
        result = save_state(filled_store, state_client, after=saved)

        assert (result.version, result.added) == (saved, False)
        assert state_client.calls == [(VolumeAction.LIST, MANIFESTS)]


class TestFailedPartWay:
    @pytest.fixture
    def failing_path(
        self, state_client: FaultyStateClient, added_paths: list[str]
    ) -> str:
        state_client.failures[added_paths[0]] = PermissionDenied(HOST)
        return added_paths[0]

    def test_failed_upload_keeps_the_previous_state_and_stops(
        self,
        filled_store: Store,
        state_client: FaultyStateClient,
        saved: StateVersion,
        failing_path: str,
    ) -> None:
        with pytest.raises(VolumeRequestError) as caught:
            save_state(filled_store, state_client, after=saved, transfer=ONE_AT_A_TIME)

        assert caught.value.action == VolumeAction.UPLOAD
        assert caught.value.path == failing_path
        assert HOST not in str(caught.value)
        assert uploaded_data(state_client) == [failing_path]
        assert read_latest_state(state_client) == saved

    def test_repeating_after_a_failed_upload_succeeds(
        self,
        filled_store: Store,
        state_client: FaultyStateClient,
        saved: StateVersion,
        failing_path: str,
    ) -> None:
        with pytest.raises(VolumeRequestError):
            save_state(filled_store, state_client, after=saved)
        del state_client.failures[failing_path]

        result = save_state(filled_store, state_client, after=saved)

        assert read_latest_state(state_client) == result.version
        assert result.version.number == 2

    def test_short_file_is_reported_and_sent_again(
        self,
        filled_store: Store,
        state_client: FaultyStateClient,
        saved: StateVersion,
        added_paths: list[str],
    ) -> None:
        state_client.shortened.add(added_paths[0])
        with pytest.raises(VolumeMismatchError) as caught:
            save_state(filled_store, state_client, after=saved)
        assert caught.value.paths == (added_paths[0],)
        assert read_latest_state(state_client) == saved
        state_client.shortened.clear()
        state_client.calls.clear()

        result = save_state(filled_store, state_client, after=saved)

        assert result.version.number == 2
        assert uploaded_data(state_client) == [added_paths[0]]

    @pytest.fixture
    def damaged_path(
        self,
        state_client: FaultyStateClient,
        saved: StateVersion,
        added_record: PartitionRecord,
    ) -> str:
        path = list_paths(saved.records)[0]
        state_client.contents[path] = state_client.contents[path][:-1]
        return path

    def test_damaged_named_file_is_never_replaced(
        self,
        filled_store: Store,
        state_client: FaultyStateClient,
        saved: StateVersion,
        damaged_path: str,
    ) -> None:
        before = dict(state_client.contents)

        with pytest.raises(DamagedStateError) as caught:
            save_state(filled_store, state_client, after=saved)

        assert caught.value.paths == (damaged_path,)
        assert state_client.contents == before
        assert state_client.called_paths(VolumeAction.UPLOAD) == []

    def test_listing_failure_uploads_nothing(
        self,
        filled_store: Store,
        state_client: FaultyStateClient,
        saved: StateVersion,
        added_paths: list[str],
    ) -> None:
        folder = added_paths[0].rpartition("/")[0]
        state_client.failures[folder] = PermissionDenied(HOST)

        with pytest.raises(VolumeRequestError) as caught:
            save_state(filled_store, state_client, after=saved)

        assert caught.value.action == VolumeAction.LIST
        assert state_client.called_paths(VolumeAction.UPLOAD) == []

    @pytest.fixture
    def changed_file(self, filled_store: Store, added_record: PartitionRecord) -> None:
        os.utime(filled_store.resolve(added_record.raw.relative_path), ns=(0, 0))

    @pytest.mark.usefixtures("changed_file")
    def test_modified_local_file_is_refused_before_any_upload(
        self,
        filled_store: Store,
        state_client: FaultyStateClient,
        saved: StateVersion,
    ) -> None:
        with pytest.raises(IntegrityError, match="missing or modified"):
            save_state(filled_store, state_client, after=saved)

        assert state_client.calls == [(VolumeAction.LIST, MANIFESTS)]


@dataclass(slots=True, kw_only=True, frozen=True)
class Outdated:
    after: StateVersion | None
    contents: dict[str, bytes]


class TestNewerState:
    @pytest.fixture(params=["first-copy", "older", "vanished"])
    def outdated(
        self,
        request: pytest.FixtureRequest,
        state_client: FaultyStateClient,
        saved: StateVersion,
        added_record: PartitionRecord,
    ) -> Outdated:
        after = None if request.param == "first-copy" else saved
        if request.param == "older":
            add_state(state_client, saved.records[:1], after=1)
        if request.param == "vanished":
            del state_client.contents[FIRST]
        state_client.calls.clear()
        return Outdated(after=after, contents=dict(state_client.contents))

    def test_is_refused_before_any_upload(
        self,
        filled_store: Store,
        state_client: FaultyStateClient,
        outdated: Outdated,
    ) -> None:
        with pytest.raises(NewerStateError):
            save_state(filled_store, state_client, after=outdated.after)

        assert state_client.contents == outdated.contents
        assert state_client.called_paths(VolumeAction.UPLOAD) == []


class TestRefusedManifest:
    @pytest.fixture
    def refusing(
        self, state_client: FaultyStateClient, added_record: PartitionRecord
    ) -> FaultyStateClient:
        state_client.refusal = DatabricksError(HOST)
        return state_client

    @pytest.fixture
    def rival_state(
        self, refusing: FaultyStateClient, saved: StateVersion
    ) -> StateVersion:
        other = FakeStateClient()
        version = add_state(other, saved.records[:1], after=1)
        refusing.rival = other.contents
        return version

    @pytest.fixture
    def own_state(
        self,
        refusing: FaultyStateClient,
        filled_store: Store,
        added_record: PartitionRecord,
    ) -> None:
        other = FakeStateClient()
        add_state(other, filled_store.manifest.records(), after=1)
        refusing.rival = other.contents

    def test_number_taken_by_another_run_is_newer_state(
        self,
        filled_store: Store,
        refusing: FaultyStateClient,
        saved: StateVersion,
        rival_state: StateVersion,
    ) -> None:
        with pytest.raises(NewerStateError):
            save_state(filled_store, refusing, after=saved)

        assert read_latest_state(refusing) == rival_state

    @pytest.mark.usefixtures("own_state")
    def test_number_holding_the_same_records_is_a_success(
        self, filled_store: Store, refusing: FaultyStateClient, saved: StateVersion
    ) -> None:
        result = save_state(filled_store, refusing, after=saved)

        assert read_latest_state(refusing) == result.version
        assert result.version.number == 2

    @pytest.mark.parametrize(
        "listing_lost",
        [
            pytest.param(False, id="number-free"),
            pytest.param(True, id="listing-fails-too"),
        ],
    )
    def test_original_error_is_raised_and_repeating_succeeds(
        self,
        filled_store: Store,
        refusing: FaultyStateClient,
        saved: StateVersion,
        listing_lost: bool,
    ) -> None:
        refusing.listing_lost = listing_lost

        with pytest.raises(VolumeRequestError) as caught:
            save_state(filled_store, refusing, after=saved)

        assert (caught.value.action, caught.value.path) == (
            VolumeAction.UPLOAD,
            SECOND,
        )
        assert HOST not in str(caught.value)
        refusing.refusal = None
        refusing.failures.clear()
        assert read_latest_state(refusing) == saved
        assert save_state(filled_store, refusing, after=saved).version.number == 2

"""Reading and adding numbered manifests in a fake state folder."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from databricks.sdk.errors import (
    AlreadyExists,
    DatabricksError,
    NotFound,
    PermissionDenied,
    ResourceConflict,
)
from databricks.sdk.mixins.files import FilesExt
from databricks.sdk.service.files import DirectoryEntry

from flightdelay.databricks.errors import (
    ManifestUnreadableError,
    NewerStateError,
    VolumeAction,
    VolumeRequestError,
)
from flightdelay.databricks.state import (
    StateFiles,
    StateOptions,
    StateVersion,
    add_state,
    read_latest_state,
)
from flightdelay.ingestion.weather.schemas import WeatherResponse
from flightdelay.ingestion.weather.transforms import prepare_weather_batches
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store

MANIFESTS = StateOptions().manifests_path
FIRST = f"{MANIFESTS}/00000001.json"
SECOND = f"{MANIFESTS}/00000002.json"
HOST = "https://secret-workspace.cloud.databricks.com"


@dataclass(slots=True, kw_only=True)
class FakeFiles:
    contents: dict[str, bytes] = field(default_factory=dict)
    directories: set[str] = field(default_factory=set)
    failures: dict[VolumeAction, Exception] = field(default_factory=dict)
    lost_reply: type[ResourceConflict] | None = None

    def add_file(self, path: str, content: bytes) -> None:
        self.contents[path] = content
        self.directories.add(path.rpartition("/")[0])

    def raise_failure(self, action: VolumeAction) -> None:
        if error := self.failures.get(action):
            raise error

    def list_directory_contents(self, directory_path: str) -> list[DirectoryEntry]:
        self.raise_failure(VolumeAction.LIST)
        if directory_path not in self.directories:
            raise NotFound(f"{HOST}: no directory")
        return [
            DirectoryEntry(path=path, is_directory=False)
            for path in self.contents
            if path.rpartition("/")[0] == directory_path
        ]

    def create_directory(self, directory_path: str) -> None:
        self.raise_failure(VolumeAction.CREATE_DIRECTORY)
        self.directories.add(directory_path)

    def upload_from(
        self, file_path: str, source_path: str, *, overwrite: bool | None = None
    ) -> None:
        self.raise_failure(VolumeAction.UPLOAD)
        if overwrite is False and file_path in self.contents:
            raise AlreadyExists(f"{HOST}: file exists")
        self.add_file(file_path, Path(source_path).read_bytes())
        if self.lost_reply is not None:
            raise self.lost_reply(f"{HOST}: file exists")

    def download_to(self, file_path: str, destination: str) -> None:
        self.raise_failure(VolumeAction.DOWNLOAD)
        if file_path not in self.contents:
            raise NotFound(f"{HOST}: no file")
        Path(destination).write_bytes(self.contents[file_path])


@pytest.fixture
def files() -> FakeFiles:
    return FakeFiles()


@pytest.fixture
def records(
    published_weather: Store, weather_body: dict[str, object]
) -> tuple[PartitionRecord, ...]:
    partition = Partition(dataset=Dataset.WEATHER, year=2023, airport="JFK")
    pairs = prepare_weather_batches(
        WeatherResponse.model_validate(weather_body),
        partition,
        40.6,
        -73.7,
        published_weather.options.batch_rows,
    )
    published_weather.publish(partition, pairs, provenance={"source": "fixture"})
    return published_weather.manifest.records()


@pytest.fixture
def filled_files(files: FakeFiles, records: tuple[PartitionRecord, ...]) -> FakeFiles:
    add_state(files, records[:1], after=None)
    add_state(files, records, after=1)
    return files


class TestRead:
    def test_sdk_client_satisfies_the_protocol(self) -> None:
        assert issubclass(FilesExt, StateFiles)

    def test_missing_folder_has_no_state(self, files: FakeFiles) -> None:
        assert read_latest_state(files) is None

    def test_folder_without_manifests_has_no_state(self, files: FakeFiles) -> None:
        files.add_file(f"{MANIFESTS}/notes.json", b"{}")

        assert read_latest_state(files) is None

    def test_highest_number_is_the_state(
        self, filled_files: FakeFiles, records: tuple[PartitionRecord, ...]
    ) -> None:
        for name in ("999999999.json", "00000009.json.tmp", "9.json"):
            filled_files.add_file(f"{MANIFESTS}/{name}", b"not a manifest")

        assert read_latest_state(filled_files) == StateVersion(
            number=2, records=records
        )

    @pytest.mark.parametrize(
        ("action", "error"),
        [
            pytest.param(VolumeAction.LIST, PermissionDenied(HOST), id="list"),
            pytest.param(VolumeAction.LIST, TimeoutError(HOST), id="list-timeout"),
            pytest.param(VolumeAction.DOWNLOAD, NotFound(HOST), id="download-gone"),
            pytest.param(VolumeAction.DOWNLOAD, DatabricksError(HOST), id="download"),
        ],
    )
    def test_failed_call_is_an_error_and_never_no_state(
        self, filled_files: FakeFiles, action: VolumeAction, error: Exception
    ) -> None:
        filled_files.failures[action] = error

        with pytest.raises(VolumeRequestError) as caught:
            read_latest_state(filled_files)

        assert caught.value.action == action
        assert caught.value.path.startswith(MANIFESTS)
        assert HOST not in str(caught.value)

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param(b"{", id="invalid-json"),
            pytest.param(b"\xff", id="not-text"),
            pytest.param(
                json.dumps({"schema_version": 1, "records": [{}]}).encode(),
                id="invalid-record",
            ),
            pytest.param(
                json.dumps({"schema_version": 2, "records": []}).encode(),
                id="other-schema-version",
            ),
        ],
    )
    def test_unreadable_newest_manifest_is_named_and_no_older_one_used(
        self, filled_files: FakeFiles, content: bytes
    ) -> None:
        filled_files.add_file(SECOND, content)

        with pytest.raises(ManifestUnreadableError) as caught:
            read_latest_state(filled_files)

        assert caught.value.name == "00000002.json"
        assert "00000002.json" in str(caught.value)


class TestAdd:
    def test_first_state_is_number_one(
        self, files: FakeFiles, records: tuple[PartitionRecord, ...]
    ) -> None:
        version = add_state(files, records, after=None)

        assert version == StateVersion(number=1, records=records)
        assert list(files.contents) == [FIRST]
        assert read_latest_state(files) == version

    def test_record_order_does_not_change_the_bytes(
        self, files: FakeFiles, records: tuple[PartitionRecord, ...]
    ) -> None:
        other = FakeFiles()

        add_state(files, records, after=None)
        add_state(other, reversed(records), after=None)

        assert len(records) > 1
        assert files.contents == other.contents

    def test_taken_number_is_refused_and_nothing_is_replaced(
        self, filled_files: FakeFiles, records: tuple[PartitionRecord, ...]
    ) -> None:
        before = dict(filled_files.contents)

        with pytest.raises(NewerStateError) as caught:
            add_state(filled_files, records[1:], after=1)

        assert caught.value.number == 2
        assert "newer state exists" in str(caught.value)
        assert HOST not in str(caught.value)
        assert filled_files.contents == before

    @pytest.mark.parametrize("error", [AlreadyExists, ResourceConflict])
    def test_saved_manifest_with_a_lost_reply_is_a_success(
        self,
        files: FakeFiles,
        records: tuple[PartitionRecord, ...],
        error: type[ResourceConflict],
    ) -> None:
        files.lost_reply = error

        assert add_state(files, records, after=None).number == 1

    @pytest.mark.parametrize(
        "action", [VolumeAction.CREATE_DIRECTORY, VolumeAction.UPLOAD]
    )
    def test_failed_call_is_reported_without_the_address(
        self,
        files: FakeFiles,
        records: tuple[PartitionRecord, ...],
        action: VolumeAction,
    ) -> None:
        files.failures[action] = PermissionDenied(HOST)

        with pytest.raises(VolumeRequestError) as caught:
            add_state(files, records, after=None)

        assert caught.value.action == action
        assert HOST not in str(caught.value)
        assert files.contents == {}

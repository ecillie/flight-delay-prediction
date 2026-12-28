"""Uploading a published local store into a fake raw volume."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import requests
from conftest import PayloadDownloader, SharedFolder
from databricks.sdk.errors import DatabricksError, NotFound, PermissionDenied
from databricks.sdk.mixins.files import FilesExt
from databricks.sdk.service.files import DirectoryEntry

from flightdelay.databricks.domain import (
    Blocker,
    BlockerReason,
    VolumeOptions,
    WantedFile,
)
from flightdelay.databricks.errors import (
    VolumeAction,
    VolumeBlockedError,
    VolumeMismatchError,
    VolumeRequestError,
)
from flightdelay.databricks.policy import list_wanted_files
from flightdelay.databricks.services import (
    VolumeFiles,
    VolumeUploadResult,
    upload_store,
)
from flightdelay.ingestion.airports.services import collect_airports
from flightdelay.storage.domain import Dataset
from flightdelay.storage.store import Store

ROOT = VolumeOptions().root
HOST = "https://secret-workspace.cloud.databricks.com"
OLD_WEATHER = f"{ROOT}/weather/year=2023/compacted/old.parquet"
OLD_AIRPORTS = f"{ROOT}/airports/old.parquet"


@dataclass(slots=True, kw_only=True, frozen=True)
class Failure:
    action: VolumeAction
    error: Exception
    path: str = ""
    after_entries: int = 0


@dataclass(slots=True, kw_only=True)
class FakeFiles:
    sizes: dict[str, int] = field(default_factory=dict)
    directories: set[str] = field(default_factory=set)
    changes: list[tuple[VolumeAction, str]] = field(default_factory=list)
    failures: list[Failure] = field(default_factory=list)
    truncated: set[str] = field(default_factory=set)
    undeletable: set[str] = field(default_factory=set)

    def add_file(self, path: str, size: int = 1) -> None:
        self.sizes[path] = size
        self.add_directory(path.rpartition("/")[0])

    def add_directory(self, path: str) -> None:
        while path.startswith(ROOT):
            self.directories.add(path)
            path = path.rpartition("/")[0]

    def find_failure(self, action: VolumeAction, path: str) -> Failure | None:
        return next(
            (
                failure
                for failure in self.failures
                if failure.action == action and path.endswith(failure.path)
            ),
            None,
        )

    def list_directory_contents(self, directory_path: str) -> Iterator[DirectoryEntry]:
        failure = self.find_failure(VolumeAction.LIST, directory_path)
        if failure is None and directory_path not in self.directories:
            raise NotFound(f"{HOST}: no directory")
        children = [
            DirectoryEntry(path=f"{path}/", is_directory=True)
            for path in sorted(self.directories)
            if path.rpartition("/")[0] == directory_path
        ] + [
            DirectoryEntry(path=path, is_directory=False, file_size=size)
            for path, size in sorted(self.sizes.items())
            if path.rpartition("/")[0] == directory_path
        ]
        if failure is None:
            yield from children
            return
        yield from children[: failure.after_entries]
        raise failure.error

    def create_directory(self, directory_path: str) -> None:
        if failure := self.find_failure(VolumeAction.CREATE_DIRECTORY, directory_path):
            raise failure.error
        self.add_directory(directory_path)

    def upload_from(
        self, file_path: str, source_path: str, *, overwrite: bool | None = None
    ) -> None:
        if failure := self.find_failure(VolumeAction.UPLOAD, file_path):
            raise failure.error
        size = Path(source_path).stat().st_size
        self.changes.append((VolumeAction.UPLOAD, file_path))
        self.add_file(file_path, size - (file_path in self.truncated))

    def delete(self, file_path: str) -> None:
        if failure := self.find_failure(VolumeAction.DELETE, file_path):
            raise failure.error
        self.changes.append((VolumeAction.DELETE, file_path))
        if file_path not in self.undeletable:
            del self.sizes[file_path]


@pytest.fixture
def published_store(
    published_flights: Store,
    published_weather: Store,
    airport_downloader: PayloadDownloader,
    shared_folder: SharedFolder,
) -> Store:
    collect_airports(published_flights, airport_downloader, shared_folder.open)
    return published_flights


@pytest.fixture
def weather_and_airports_store(
    published_weather: Store,
    airport_downloader: PayloadDownloader,
    shared_folder: SharedFolder,
) -> Store:
    collect_airports(published_weather, airport_downloader, shared_folder.open)
    return published_weather


@pytest.fixture(params=["published_store", "weather_and_airports_store"])
def either_store(request: pytest.FixtureRequest) -> Store:
    return request.getfixturevalue(request.param)


@pytest.fixture
def wanted(published_store: Store) -> tuple[WantedFile, ...]:
    return list_wanted_files(published_store)


@pytest.fixture
def expected(wanted: tuple[WantedFile, ...]) -> dict[str, int]:
    return {f"{ROOT}/{file.volume_path}": file.size_bytes for file in wanted}


@pytest.fixture
def volume() -> FakeFiles:
    return FakeFiles()


@pytest.fixture
def outdated_volume(volume: FakeFiles) -> FakeFiles:
    volume.add_file(OLD_WEATHER)
    volume.add_file(OLD_AIRPORTS)
    return volume


class TestUpload:
    def test_sdk_client_satisfies_the_protocol(self) -> None:
        assert issubclass(FilesExt, VolumeFiles)

    def test_empty_volume_receives_exactly_the_wanted_files(
        self, published_store: Store, volume: FakeFiles, expected: dict[str, int]
    ) -> None:
        result = upload_store(published_store, volume)

        assert volume.sizes == expected
        assert result == VolumeUploadResult(
            uploaded=len(expected), deleted=0, already_present=0
        )

    def test_second_run_uploads_nothing(
        self, published_store: Store, volume: FakeFiles, expected: dict[str, int]
    ) -> None:
        upload_store(published_store, volume)
        volume.changes.clear()

        result = upload_store(published_store, volume)

        assert volume.changes == []
        assert result == VolumeUploadResult(
            uploaded=0, deleted=0, already_present=len(expected)
        )

    def test_extras_are_deleted_after_every_upload(
        self,
        published_store: Store,
        outdated_volume: FakeFiles,
        expected: dict[str, int],
    ) -> None:
        result = upload_store(published_store, outdated_volume)

        actions = [action for action, _ in outdated_volume.changes]
        assert (
            actions == [VolumeAction.UPLOAD] * len(expected) + [VolumeAction.DELETE] * 2
        )
        assert outdated_volume.sizes == expected
        assert result.deleted == 2

    def test_files_outside_the_dataset_folders_are_left_alone(
        self, published_store: Store, volume: FakeFiles, expected: dict[str, int]
    ) -> None:
        outside = {f"{ROOT}/notes.csv": 3, f"{ROOT}/other/old.parquet": 4}
        for path, size in outside.items():
            volume.add_file(path, size)

        upload_store(published_store, volume)

        assert volume.sizes == expected | outside


class TestFlightFiles:
    on_volume = {
        f"{ROOT}/flights/year=2023/month=01/old.parquet": 3,
        f"{ROOT}/flights/year=2019/month=12/old.parquet": 4,
        f"{ROOT}/flights/year=2023/old.parquet": 5,
        f"{ROOT}/flights/old.parquet": 6,
        f"{ROOT}/flights/notes.csv": 7,
    }

    def test_flight_records_upload_no_flight_file(
        self, published_store: Store, volume: FakeFiles
    ) -> None:
        upload_store(published_store, volume)

        assert published_store.manifest.records(Dataset.FLIGHTS)
        assert volume.sizes
        assert [path for path in volume.sizes if "/flights/" in path] == []

    def test_files_on_the_volume_are_kept_and_do_not_block(
        self, either_store: Store, volume: FakeFiles
    ) -> None:
        for path, size in self.on_volume.items():
            volume.add_file(path, size)

        result = upload_store(either_store, volume)

        assert self.on_volume.items() <= volume.sizes.items()
        assert [path for _, path in volume.changes if "/flights/" in path] == []
        assert result.uploaded > 0
        assert result.deleted == 0

    @pytest.mark.parametrize("layer", ["raw", "cleaned"])
    @pytest.mark.parametrize("damage", ["missing", "modified"])
    def test_damaged_local_file_does_not_stop_the_upload(
        self,
        published_store: Store,
        volume: FakeFiles,
        expected: dict[str, int],
        layer: str,
        damage: str,
    ) -> None:
        record = published_store.manifest.records(Dataset.FLIGHTS)[0]
        info = record.raw if layer == "raw" else record.cleaned
        path = published_store.resolve(info.relative_path)
        if damage == "missing":
            path.unlink()
        if damage == "modified":
            path.write_bytes(b"changed")

        upload_store(published_store, volume)

        assert volume.sizes == expected


class TestBlocked:
    def test_every_blocker_is_reported_and_nothing_changes(
        self, published_store: Store, outdated_volume: FakeFiles
    ) -> None:
        outdated_volume.add_file(f"{ROOT}/airports/notes.csv")
        outdated_volume.add_file(f"{ROOT}/weather/year=2022/compacted/old.parquet")
        before = dict(outdated_volume.sizes)

        with pytest.raises(VolumeBlockedError) as caught:
            upload_store(published_store, outdated_volume)

        assert caught.value.blockers == (
            Blocker(
                path="airports/notes.csv",
                reason=BlockerReason.PATH_FITS_NO_PARTITION,
            ),
            Blocker(
                path="weather/year=2022/compacted/old.parquet",
                reason=BlockerReason.PARTITION_NOT_IN_STORE,
            ),
        )
        assert outdated_volume.changes == []
        assert outdated_volume.sizes == before


class TestFailedCall:
    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(DatabricksError(HOST), id="databricks"),
            pytest.param(requests.ConnectionError(HOST), id="requests"),
            pytest.param(TimeoutError(HOST), id="retries-exhausted"),
        ],
    )
    @pytest.mark.parametrize(
        ("action", "suffix"),
        [
            pytest.param(VolumeAction.LIST, "/weather", id="list"),
            pytest.param(VolumeAction.CREATE_DIRECTORY, "/airports", id="mkdir"),
            pytest.param(VolumeAction.UPLOAD, ".parquet", id="upload"),
        ],
    )
    def test_nothing_is_deleted_and_the_address_is_withheld(
        self,
        published_store: Store,
        outdated_volume: FakeFiles,
        action: VolumeAction,
        suffix: str,
        error: Exception,
    ) -> None:
        outdated_volume.failures.append(
            Failure(action=action, path=suffix, error=error)
        )

        with pytest.raises(VolumeRequestError) as caught:
            upload_store(published_store, outdated_volume)

        assert caught.value.action == action
        assert caught.value.path.startswith(ROOT)
        assert caught.value.path.endswith(suffix)
        assert type(error).__name__ in str(caught.value)
        assert HOST not in str(caught.value)
        assert caught.value.__cause__ is error
        assert {OLD_WEATHER, OLD_AIRPORTS} <= outdated_volume.sizes.keys()

    def test_failed_delete_is_reported_with_its_path(
        self, published_store: Store, outdated_volume: FakeFiles
    ) -> None:
        outdated_volume.failures.append(
            Failure(action=VolumeAction.DELETE, error=PermissionDenied(HOST))
        )

        with pytest.raises(VolumeRequestError) as caught:
            upload_store(published_store, outdated_volume)

        assert caught.value.action == VolumeAction.DELETE
        assert caught.value.path in {OLD_WEATHER, OLD_AIRPORTS}

    @pytest.mark.parametrize(
        "failure",
        [
            pytest.param(
                Failure(
                    action=VolumeAction.LIST,
                    path="/compacted",
                    error=NotFound(HOST),
                ),
                id="listed-subfolder-not-found",
            ),
            pytest.param(
                Failure(
                    action=VolumeAction.LIST,
                    path="/airports",
                    error=NotFound(HOST),
                    after_entries=1,
                ),
                id="not-found-after-a-first-entry",
            ),
        ],
    )
    def test_partial_listing_is_never_taken_as_empty(
        self, published_store: Store, outdated_volume: FakeFiles, failure: Failure
    ) -> None:
        outdated_volume.failures.append(failure)

        with pytest.raises(VolumeRequestError) as caught:
            upload_store(published_store, outdated_volume)

        assert caught.value.action == VolumeAction.LIST
        assert outdated_volume.changes == []


class TestMismatchAfterwards:
    def test_other_size_is_reported(
        self,
        published_store: Store,
        volume: FakeFiles,
        wanted: tuple[WantedFile, ...],
    ) -> None:
        path = wanted[0].volume_path
        volume.truncated.add(f"{ROOT}/{path}")

        with pytest.raises(VolumeMismatchError) as caught:
            upload_store(published_store, volume)

        assert caught.value.paths == (path,)

    def test_surviving_extra_is_reported(
        self, published_store: Store, outdated_volume: FakeFiles
    ) -> None:
        outdated_volume.undeletable.add(OLD_AIRPORTS)

        with pytest.raises(VolumeMismatchError) as caught:
            upload_store(published_store, outdated_volume)

        assert caught.value.paths == ("airports/old.parquet",)

"""The comparison between a published local store and a raw volume listing."""

from dataclasses import replace

import pytest
from conftest import PayloadDownloader, SharedFolder

from flightdelay.databricks.domain import (
    Blocker,
    BlockerReason,
    RemoteFile,
    VolumePlan,
    WantedFile,
)
from flightdelay.databricks.policy import list_wanted_files, plan_volume_changes
from flightdelay.ingestion.airports.services import collect_airports
from flightdelay.ingestion.weather.schemas import WeatherResponse
from flightdelay.ingestion.weather.transforms import prepare_weather_batches
from flightdelay.storage.analytics import compact_weather
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.errors import IntegrityError
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store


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
def compacted_record(published_store: Store) -> PartitionRecord:
    return compact_weather(published_store, 2023)


@pytest.fixture
def stale_compaction(
    published_store: Store,
    compacted_record: PartitionRecord,
    weather_body: dict[str, object],
    weather_partition: Partition,
) -> PartitionRecord:
    payload = WeatherResponse.model_validate(weather_body)
    pairs = prepare_weather_batches(
        payload, weather_partition, 33.6, -84.4, published_store.options.batch_rows
    )
    published_store.publish(weather_partition, pairs, provenance={}, force=True)
    return compacted_record


def raw_volume_path(record: PartitionRecord) -> str:
    return record.raw.relative_path.removeprefix("raw/")


def mirror(files: tuple[WantedFile, ...]) -> tuple[RemoteFile, ...]:
    return tuple(
        RemoteFile(path=file.volume_path, size_bytes=file.size_bytes) for file in files
    )


class TestWantedFiles:
    def test_names_only_committed_raw_files(self, published_store: Store) -> None:
        published_store.options.root.joinpath(
            "raw", "airports", "stray.parquet"
        ).touch()

        wanted = list_wanted_files(published_store)

        records = published_store.manifest.records()
        assert sorted(file.volume_path for file in wanted) == sorted(
            raw_volume_path(record) for record in records
        )
        for file in wanted:
            assert file.local_path == published_store.resolve(f"raw/{file.volume_path}")
            assert file.size_bytes == file.local_path.stat().st_size

    def test_current_compaction_replaces_airport_files(
        self, published_store: Store, compacted_record: PartitionRecord
    ) -> None:
        weather = [
            file.volume_path
            for file in list_wanted_files(published_store)
            if file.volume_path.startswith("weather/")
        ]

        assert weather == [raw_volume_path(compacted_record)]

    def test_stale_compaction_yields_airport_files(
        self, published_store: Store, stale_compaction: PartitionRecord
    ) -> None:
        weather = [
            file.volume_path
            for file in list_wanted_files(published_store)
            if file.volume_path.startswith("weather/")
        ]

        assert weather == [
            raw_volume_path(record)
            for record in published_store.manifest.records(Dataset.WEATHER)
        ]

    @pytest.mark.parametrize("layer", ["raw", "cleaned"])
    @pytest.mark.parametrize("damage", ["missing", "modified"])
    def test_damaged_local_file_is_refused(
        self, published_store: Store, layer: str, damage: str
    ) -> None:
        record = published_store.manifest.records(Dataset.FLIGHTS)[0]
        info = record.raw if layer == "raw" else record.cleaned
        path = published_store.resolve(info.relative_path)
        if damage == "missing":
            path.unlink()
        if damage == "modified":
            path.write_bytes(b"changed")

        with pytest.raises(IntegrityError):
            list_wanted_files(published_store)


class TestVolumePlan:
    flight_extra = "flights/year=2023/month=01/old.parquet"

    @pytest.fixture
    def wanted(self, published_store: Store) -> tuple[WantedFile, ...]:
        return list_wanted_files(published_store)

    def test_matching_listing_changes_nothing(
        self, wanted: tuple[WantedFile, ...]
    ) -> None:
        assert plan_volume_changes(wanted, mirror(wanted)) == VolumePlan()

    def test_empty_listing_uploads_everything(
        self, wanted: tuple[WantedFile, ...]
    ) -> None:
        plan = plan_volume_changes(wanted, ())

        assert set(plan.uploads) == set(wanted)
        assert plan.deletions == plan.blockers == ()

    def test_other_size_is_uploaded_not_deleted(
        self, wanted: tuple[WantedFile, ...]
    ) -> None:
        first, *rest = mirror(wanted)
        resized = replace(first, size_bytes=first.size_bytes + 1)

        plan = plan_volume_changes(wanted, (resized, *rest))

        assert [file.volume_path for file in plan.uploads] == [first.path]
        assert plan.deletions == plan.blockers == ()

    @pytest.mark.parametrize(
        "path",
        [
            pytest.param(flight_extra, id="flight-month"),
            pytest.param("weather/year=2023/compacted/old.parquet", id="compacted"),
            pytest.param("weather/year=2023/airport=ORD/old.parquet", id="airport"),
            pytest.param("airports/old.parquet", id="airport-list"),
        ],
    )
    def test_unnamed_file_in_a_held_partition_is_deleted(
        self, wanted: tuple[WantedFile, ...], path: str
    ) -> None:
        extra = RemoteFile(path=path, size_bytes=1)

        plan = plan_volume_changes(wanted, (*mirror(wanted), extra))

        assert plan == VolumePlan(deletions=(extra,))

    @pytest.mark.parametrize(
        ("path", "reason"),
        [
            pytest.param(
                "flights/year=2023/month=02/old.parquet",
                BlockerReason.PARTITION_NOT_IN_STORE,
                id="flight-month",
            ),
            pytest.param(
                "weather/year=2022/compacted/old.parquet",
                BlockerReason.PARTITION_NOT_IN_STORE,
                id="weather-year",
            ),
            *[
                pytest.param(path, BlockerReason.PATH_FITS_NO_PARTITION, id=path)
                for path in (
                    "stray.parquet",
                    "other/old.parquet",
                    "flights/old.parquet",
                    "flights/year=2023/month=1/old.parquet",
                    "flights/year=2023/month=13/old.parquet",
                    "weather/year=2023/old.parquet",
                    "airports/nested/old.parquet",
                    "airports/notes.csv",
                )
            ],
        ],
    )
    def test_blocker_withholds_every_change(
        self, wanted: tuple[WantedFile, ...], path: str, reason: BlockerReason
    ) -> None:
        deletable = RemoteFile(path=self.flight_extra, size_bytes=1)
        blocking = RemoteFile(path=path, size_bytes=1)

        plan = plan_volume_changes(wanted, (deletable, blocking))

        assert plan == VolumePlan(blockers=(Blocker(path=path, reason=reason),))

    def test_empty_store_blocks_every_remote_file(
        self, wanted: tuple[WantedFile, ...]
    ) -> None:
        plan = plan_volume_changes((), mirror(wanted))

        assert plan.uploads == plan.deletions == ()
        assert len(plan.blockers) == len(wanted)

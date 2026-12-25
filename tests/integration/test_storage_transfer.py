import shutil
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import pytest

from flightdelay.ingestion.weather.schemas import WeatherResponse
from flightdelay.ingestion.weather.transforms import prepare_weather_batches
from flightdelay.storage.analytics import audit_store, create_views, open_analytics
from flightdelay.storage.domain import BatchPair, Partition
from flightdelay.storage.errors import IntegrityError, WriterBusyError
from flightdelay.storage.schemas import FileInfo, PartitionRecord
from flightdelay.storage.store import Store, create_store, writer_lock
from flightdelay.storage.transfer import adopt_records, find_missing_files, place_file


@dataclass(slots=True, kw_only=True, frozen=True)
class Transfer:
    origin: Store
    target: Store
    records: tuple[PartitionRecord, ...]

    def download(self, info: FileInfo) -> Path:
        staged = self.target.options.root.joinpath(
            ".staging", info.relative_path.replace("/", "_")
        )
        shutil.copyfile(self.origin.resolve(info.relative_path), staged)
        return staged

    def place(self, info: FileInfo) -> None:
        place_file(self.target, info, self.download(info))

    def place_missing(self) -> None:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(self.place, find_missing_files(self.target, self.records)))


def list_files(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def target_store(store: Store, tmp_path: Path) -> Store:
    return create_store(replace(store.options, root=tmp_path.joinpath("restored")))


@pytest.fixture
def transfer(
    published_flights: Store, published_weather: Store, target_store: Store
) -> Transfer:
    return Transfer(
        origin=published_flights,
        target=target_store,
        records=published_weather.manifest.records(),
    )


@pytest.fixture
def placed(transfer: Transfer) -> Transfer:
    transfer.place_missing()
    return transfer


class TestTakeIn:
    @pytest.fixture
    def plainly_copied(self, transfer: Transfer) -> Transfer:
        for layer in ("raw", "cleaned"):
            shutil.copytree(
                transfer.origin.options.root.joinpath(layer),
                transfer.target.options.root.joinpath(layer),
                copy_function=shutil.copyfile,
            )
        return transfer

    def test_copied_files_are_complete_audited_and_keep_legacy_ids(
        self,
        placed: Transfer,
        flight_partition: Partition,
        weather_partition: Partition,
    ) -> None:
        adopt_records(placed.target, placed.records)

        assert placed.target.is_complete(flight_partition)
        assert placed.target.is_complete(weather_partition)
        assert placed.target.manifest.records() == placed.records
        assert audit_store(placed.target)["unreferenced_files"] == []
        assert find_missing_files(placed.target, placed.records) == ()
        with closing(open_analytics(placed.target)) as connection:
            create_views(placed.target, connection)
            rows = connection.execute(
                "SELECT rowid FROM raw_ontime_flights ORDER BY rowid"
            ).fetchall()
        assert rows == [(10,), (20,), (21,)]

    def test_plain_copy_counts_as_missing_until_placed(
        self, plainly_copied: Transfer
    ) -> None:
        missing = find_missing_files(plainly_copied.target, plainly_copied.records)
        assert len(missing) == 4

        plainly_copied.place_missing()

        assert find_missing_files(plainly_copied.target, plainly_copied.records) == ()


class TestRefusedFile:
    @pytest.fixture
    def info(self, transfer: Transfer) -> FileInfo:
        return transfer.records[0].raw

    @pytest.fixture(
        params=[
            pytest.param((0, "checksum mismatch"), id="checksum"),
            pytest.param((1, "size mismatch"), id="size"),
        ]
    )
    def damaged(
        self, request: pytest.FixtureRequest, transfer: Transfer, info: FileInfo
    ) -> tuple[Path, str]:
        extra, reason = request.param
        staged = transfer.download(info)
        staged.write_bytes(bytes(info.size_bytes + extra))
        return staged, reason

    def test_damaged_file_is_not_moved_and_manifest_is_unchanged(
        self, transfer: Transfer, info: FileInfo, damaged: tuple[Path, str]
    ) -> None:
        staged, reason = damaged
        manifest = transfer.target.options.manifest_path.read_bytes()

        with pytest.raises(IntegrityError, match=reason):
            place_file(transfer.target, info, staged)

        assert staged.is_file()
        assert not transfer.target.resolve(info.relative_path).exists()
        assert transfer.target.options.manifest_path.read_bytes() == manifest

    def test_one_missing_record_stops_every_commit(self, transfer: Transfer) -> None:
        first = transfer.records[0]
        transfer.place(first.raw)
        transfer.place(first.cleaned)

        with pytest.raises(IntegrityError, match="missing or modified"):
            adopt_records(transfer.target, transfer.records)

        assert transfer.target.manifest.records() == ()

    def test_busy_writer_is_reported(self, placed: Transfer) -> None:
        with writer_lock(placed.target.options), pytest.raises(WriterBusyError):
            adopt_records(placed.target, placed.records)


def with_raw_path(path: str, record: PartitionRecord) -> PartitionRecord:
    raw = record.raw.model_copy(update={"relative_path": path})
    return record.model_copy(update={"raw": raw})


def with_fields(
    update: Mapping[str, object], record: PartitionRecord
) -> PartitionRecord:
    return record.model_copy(update=update)


class TestRefusedLocation:
    @pytest.fixture(
        params=[
            pytest.param(partial(with_raw_path, "../outside.parquet"), id="parent"),
            pytest.param(partial(with_raw_path, "/tmp/outside.parquet"), id="root"),
            pytest.param(
                partial(with_raw_path, "metadata/ingestion.sqlite"), id="manifest"
            ),
            pytest.param(partial(with_fields, {"generation": "A" * 32}), id="hex"),
            pytest.param(partial(with_fields, {"partition_key": "x"}), id="key"),
            pytest.param(partial(with_fields, {"airport": "../.."}), id="airport"),
        ]
    )
    def hostile(
        self, request: pytest.FixtureRequest, transfer: Transfer
    ) -> tuple[PartitionRecord, ...]:
        first, second = transfer.records
        return first, request.param(second)

    @pytest.mark.parametrize(
        "take_in",
        [
            pytest.param(find_missing_files, id="find"),
            pytest.param(adopt_records, id="adopt"),
        ],
    )
    def test_record_is_refused_before_anything_is_written(
        self,
        placed: Transfer,
        hostile: tuple[PartitionRecord, ...],
        take_in: Callable[[Store, Iterable[PartitionRecord]], object],
    ) -> None:
        before = list_files(placed.target.options.root)

        with pytest.raises(IntegrityError):
            take_in(placed.target, hostile)

        after = list_files(placed.target.options.root)
        after.pop(placed.target.options.manifest_path.with_suffix(".lock"), None)
        assert after == before

    @pytest.fixture
    def escaping_link(self, transfer: Transfer, tmp_path: Path) -> Path:
        outside = tmp_path.joinpath("outside")
        outside.mkdir()
        transfer.target.options.root.joinpath("raw").symlink_to(outside)
        return outside

    def test_link_out_of_the_data_folder_is_refused(
        self, transfer: Transfer, escaping_link: Path
    ) -> None:
        info = transfer.records[0].raw
        staged = transfer.download(info)

        with pytest.raises(IntegrityError, match="escapes storage root"):
            place_file(transfer.target, info, staged)

        assert list(escaping_link.iterdir()) == []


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
        self,
        target_store: Store,
        weather_body: dict[str, object],
        weather_partition: Partition,
    ) -> PartitionRecord:
        pairs = prepare_weather_batches(
            WeatherResponse.model_validate(weather_body),
            weather_partition,
            33.6,
            -84.4,
            target_store.options.batch_rows,
        )
        return target_store.publish(
            weather_partition, pairs, provenance={"source": "local"}
        )

    def test_incoming_version_wins_and_local_partitions_stay(
        self,
        local_flights: PartitionRecord,
        local_weather: PartitionRecord,
        published_flights: Store,
        target_store: Store,
        flight_partition: Partition,
    ) -> None:
        incoming = Transfer(
            origin=published_flights,
            target=target_store,
            records=published_flights.manifest.records(),
        )
        local_files = [
            target_store.resolve(info.relative_path)
            for record in (local_flights, local_weather)
            for info in (record.raw, record.cleaned)
        ]
        incoming.place_missing()

        adopt_records(target_store, incoming.records)

        assert target_store.manifest.records() == (*incoming.records, local_weather)
        assert target_store.manifest.get(flight_partition) != local_flights
        assert all(path.is_file() for path in local_files)

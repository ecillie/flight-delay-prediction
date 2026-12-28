import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from conftest import SharedFolder

from flightdelay.ingestion.airports.services import collect_airports
from flightdelay.ingestion.airports.transforms import prepare_airport_pair
from flightdelay.ingestion.common.domain import Downloader, RequestParams
from flightdelay.ingestion.on_time.services import collect_flights
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store


@dataclass(slots=True, kw_only=True, frozen=True)
class RecordingDownloader:
    payload: bytes
    urls: list[str] = field(default_factory=list)

    def fetch(self, url: str, params: RequestParams | None = None) -> bytes:
        self.urls.append(url)
        return self.payload


def read_airport_rows(
    store: Store, record: PartitionRecord
) -> dict[str, dict[str, object]]:
    table = pq.read_table(store.resolve(record.cleaned.relative_path))
    return {row["airport_code"]: row for row in table.to_pylist()}


def delete_file(path: Path) -> None:
    path.unlink()


def truncate_file(path: Path) -> None:
    path.write_bytes(b"damaged")


class TestCollectors:
    @pytest.fixture
    def collected_flights(
        self, store: Store, shared_folder: SharedFolder, flight_partition: Partition
    ) -> Store:
        collect_flights(store, shared_folder.open, flight_partition)
        return store

    @pytest.fixture
    def downloader(self, airport_downloader: Downloader) -> RecordingDownloader:
        return RecordingDownloader(payload=airport_downloader.fetch("source"))

    @pytest.fixture
    def stored_codes(self, request: pytest.FixtureRequest) -> tuple[str, ...]:
        return request.param

    @pytest.fixture
    def stored_record(
        self,
        collected_flights: Store,
        airport_downloader: Downloader,
        stored_codes: tuple[str, ...],
    ) -> PartitionRecord:
        pair = prepare_airport_pair(airport_downloader.fetch("source"), stored_codes)
        return collected_flights.publish(
            Partition(dataset=Dataset.AIRPORTS),
            (pair,),
            provenance={"provider": "legacy"},
        )

    @pytest.fixture
    def outdated_record(
        self, collected_flights: Store, airport_downloader: Downloader
    ) -> PartitionRecord:
        payload = airport_downloader.fetch("source").replace(b"Atlanta", b"Outdated")
        pair = prepare_airport_pair(payload, ("ATL", "ORD"))
        return collected_flights.publish(
            Partition(dataset=Dataset.AIRPORTS),
            (pair,),
            provenance={"provider": "legacy"},
        )

    @pytest.fixture
    def outdated_rows(
        self, collected_flights: Store, outdated_record: PartitionRecord
    ) -> dict[str, dict[str, object]]:
        return read_airport_rows(collected_flights, outdated_record)

    @pytest.fixture
    def partial_downloader(self, airport_downloader: Downloader) -> RecordingDownloader:
        lines = airport_downloader.fetch("source").splitlines(keepends=True)
        listed = b"".join(line for line in lines if not line.startswith(b"JFK,"))
        return RecordingDownloader(payload=listed)

    @pytest.fixture(
        params=[
            pytest.param(delete_file, id="missing"),
            pytest.param(truncate_file, id="damaged"),
        ]
    )
    def damage(self, request: pytest.FixtureRequest) -> Callable[[Path], None]:
        return request.param

    @pytest.fixture(params=["raw", "cleaned"])
    def broken_partition(
        self,
        request: pytest.FixtureRequest,
        collected_flights: Store,
        downloader: RecordingDownloader,
        damage: Callable[[Path], None],
    ) -> None:
        record = collect_airports(collected_flights, downloader)
        info = getattr(record, request.param)
        damage(collected_flights.resolve(info.relative_path))

    def test_airports_follow_committed_flights(
        self, collected_flights: Store, airport_downloader: Downloader
    ) -> None:
        record = collect_airports(collected_flights, airport_downloader)
        assert record.rows == 2

    @pytest.mark.parametrize(
        "stored_codes",
        [
            pytest.param(("ATL", "JFK"), id="exact"),
            pytest.param(("ATL", "JFK", "ORD"), id="superset"),
        ],
        indirect=True,
    )
    def test_covering_rows_skip_download(
        self,
        collected_flights: Store,
        stored_record: PartitionRecord,
        downloader: RecordingDownloader,
    ) -> None:
        record = collect_airports(collected_flights, downloader)
        assert record == stored_record
        assert downloader.urls == []

    @pytest.mark.parametrize("stored_codes", [("ATL", "JFK")], indirect=True)
    def test_force_downloads_despite_covering_rows(
        self,
        collected_flights: Store,
        stored_record: PartitionRecord,
        downloader: RecordingDownloader,
    ) -> None:
        record = collect_airports(collected_flights, downloader, force=True)
        assert record.generation != stored_record.generation
        assert len(downloader.urls) == 1

    @pytest.mark.parametrize("stored_codes", [("ATL",)], indirect=True)
    @pytest.mark.usefixtures("stored_record")
    def test_uncovered_code_downloads_once(
        self, collected_flights: Store, downloader: RecordingDownloader
    ) -> None:
        record = collect_airports(collected_flights, downloader)
        assert set(read_airport_rows(collected_flights, record)) == {"ATL", "JFK"}
        assert len(downloader.urls) == 1

    def test_unlisted_code_keeps_empty_row_and_warns(
        self,
        collected_flights: Store,
        partial_downloader: RecordingDownloader,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        first = collect_airports(collected_flights, partial_downloader)
        second = collect_airports(collected_flights, partial_downloader)
        row = read_airport_rows(collected_flights, first)["JFK"]
        assert {name for name, value in row.items() if value is not None} == {
            "airport_code"
        }
        assert [
            entry.getMessage()
            for entry in caplog.records
            if entry.levelname == "WARNING"
        ] == ["Airport source does not list JFK"]
        assert second == first
        assert len(partial_downloader.urls) == 1

    @pytest.mark.usefixtures("broken_partition")
    def test_broken_partition_is_rebuilt(
        self, collected_flights: Store, downloader: RecordingDownloader
    ) -> None:
        record = collect_airports(collected_flights, downloader)
        assert set(read_airport_rows(collected_flights, record)) == {"ATL", "JFK"}
        assert collected_flights.is_complete(Partition(dataset=Dataset.AIRPORTS))
        assert len(downloader.urls) == 2

    def test_new_codes_leave_stored_rows_unchanged(
        self,
        collected_flights: Store,
        outdated_rows: dict[str, dict[str, object]],
        downloader: RecordingDownloader,
    ) -> None:
        record = collect_airports(collected_flights, downloader)
        rows = read_airport_rows(collected_flights, record)
        assert set(rows) == {"ATL", "JFK", "ORD"}
        assert {code: rows[code] for code in outdated_rows} == outdated_rows
        assert rows["JFK"]["airport_name"] == "New York"

    @pytest.mark.usefixtures("outdated_record")
    def test_force_replaces_stored_rows(
        self, collected_flights: Store, downloader: RecordingDownloader
    ) -> None:
        record = collect_airports(collected_flights, downloader, force=True)
        rows = read_airport_rows(collected_flights, record)
        assert {code: row["airport_name"] for code, row in rows.items()} == {
            "ATL": "Atlanta",
            "JFK": "New York",
        }

    @pytest.mark.usefixtures("outdated_record")
    def test_added_codes_keep_prior_provenance(
        self, collected_flights: Store, downloader: RecordingDownloader
    ) -> None:
        record = collect_airports(collected_flights, downloader)
        assert json.loads(record.provenance_json) == {
            "provider": "OurAirports",
            "url": downloader.urls[0],
            "source_sha256": hashlib.sha256(downloader.payload).hexdigest(),
            "airport_codes": ["JFK"],
            "flight_generations": {
                item.partition_key: item.generation
                for item in collected_flights.manifest.records(Dataset.FLIGHTS)
            },
            "prior": {"provider": "legacy"},
        }

    @pytest.mark.usefixtures("outdated_record")
    def test_added_codes_count_matches_files(
        self, collected_flights: Store, downloader: RecordingDownloader
    ) -> None:
        record = collect_airports(collected_flights, downloader)
        assert [
            pq.read_metadata(collected_flights.resolve(info.relative_path)).num_rows
            for info in (record.raw, record.cleaned)
        ] == [record.rows, record.rows]
        assert record.rows == 3

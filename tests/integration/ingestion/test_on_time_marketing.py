import json
from contextlib import closing

import pandas as pd
import pyarrow.parquet as pq
import pytest
from conftest import SharedFolder, refuse_shared_source

from flightdelay.ingestion.on_time.carriers import (
    CarrierOptions,
    UnknownReportingYearError,
)
from flightdelay.ingestion.on_time.services import collect_flights
from flightdelay.storage.analytics import audit_store, create_views, open_analytics
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.schemas import PartitionRecord, flight_schemas
from flightdelay.storage.store import Store
from flightdelay.storage.util import file_hash, schema_hash

FILLED = tuple(target for target, _ in CarrierOptions().filled_columns)


def read_columns(
    store: Store, record: PartitionRecord, names: tuple[str, ...]
) -> list[dict[str, list[object]]]:
    return [
        pq.ParquetFile(store.resolve(info.relative_path))
        .read(columns=list(names))
        .to_pydict()
        for info in (record.raw, record.cleaned)
    ]


class TestReportingColumns:
    @pytest.fixture
    def mixed_folder(
        self, shared_folder: SharedFolder, marketing_frame: pd.DataFrame, year: int
    ) -> SharedFolder:
        frame = marketing_frame.assign(
            Operating_Airline=["9E", "ZW", "OO"],
            IATA_Code_Operating_Airline=["9E", "ZW", "OO"],
        )
        shared_folder.publish(frame, year, 1)
        return shared_folder

    @pytest.mark.parametrize(
        ("year", "expected"),
        [
            pytest.param(
                2024,
                (
                    ["9E", None, "OO"],
                    [20363, None, 20304],
                    ["9E", None, "OO"],
                    [11, None, 33],
                ),
                id="listed-2024",
            ),
            pytest.param(
                2025,
                (
                    [None, None, "OO"],
                    [None, None, 20304],
                    [None, None, "OO"],
                    [None, None, 33],
                ),
                id="9E-stopped-filing-2025",
            ),
            pytest.param(
                2026,
                (
                    [None, None, "OO"],
                    [None, None, 20304],
                    [None, None, "OO"],
                    [None, None, 33],
                ),
                id="2026",
            ),
        ],
    )
    def test_filled_only_for_airlines_that_filed_that_year(
        self,
        store: Store,
        mixed_folder: SharedFolder,
        year: int,
        expected: tuple[list[object], ...],
    ) -> None:
        partition = Partition(dataset=Dataset.FLIGHTS, year=year, month=1)
        record = collect_flights(store, mixed_folder.open, partition)
        assert record.rows == 3
        for table in read_columns(store, record, FILLED):
            assert table == dict(zip(FILLED, expected, strict=True))

    def test_marketing_columns_and_provenance_are_kept(
        self, store: Store, shared_folder: SharedFolder, flight_partition: Partition
    ) -> None:
        record = collect_flights(store, shared_folder.open, flight_partition)
        names = ("Marketing_Airline_Network", "Operating_Airline", "record_id")
        for table in read_columns(store, record, names):
            assert table["Marketing_Airline_Network"] == ["DL", "AA", "UA"]
            assert table["Operating_Airline"] == ["9E", "OH", "OO"]
            assert table["record_id"][0] == "bts:2023:01:1"
        month = shared_folder.open().read_month(flight_partition)
        provenance = json.loads(record.provenance_json)
        assert provenance["url"] == month.record.url
        assert provenance["sha256"] == month.record.sha256
        assert provenance["source_sha256"] == month.record.source_sha256
        assert provenance["downloaded_at"] == month.record.downloaded_at
        assert provenance["shared_path"] == month.path

    @pytest.mark.parametrize(
        ("year", "month"),
        [
            pytest.param(2022, 12, id="before-2023"),
            pytest.param(2099, 1, id="not-in-the-table"),
        ],
    )
    def test_year_outside_the_table_publishes_nothing(
        self, store: Store, year: int, month: int
    ) -> None:
        partition = Partition(dataset=Dataset.FLIGHTS, year=year, month=month)
        with pytest.raises(UnknownReportingYearError) as caught:
            collect_flights(store, refuse_shared_source, partition)
        assert caught.value.year == year
        assert store.manifest.records() == ()


class TestExistingFlightFiles:
    @pytest.fixture
    def legacy_store(
        self, published_flights: Store, flight_partition: Partition
    ) -> Store:
        record = published_flights.manifest.get(flight_partition)
        assert record is not None
        schemas = flight_schemas(legacy=True)
        updates = {}
        for layer, schema in (("raw", schemas.raw), ("cleaned", schemas.cleaned)):
            info = getattr(record, layer)
            path = published_flights.resolve(info.relative_path)
            table = pq.ParquetFile(path).read().select(schema.names)
            pq.write_table(table, path)
            stat = path.stat()
            updates[layer] = info.model_copy(
                update={
                    "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "sha256": file_hash(path),
                    "schema_sha256": schema_hash(schema),
                }
            )
        published_flights.manifest.commit(record.model_copy(update=updates))
        return published_flights

    def test_old_files_remain_complete_and_skip_download(
        self,
        legacy_store: Store,
        flight_partition: Partition,
    ) -> None:
        assert legacy_store.is_complete(flight_partition)
        assert (
            collect_flights(legacy_store, refuse_shared_source, flight_partition).rows
            == 3
        )
        audit_store(legacy_store)

    def test_old_view_preserves_ids_and_exposes_null_marketing_fields(
        self, legacy_store: Store
    ) -> None:
        with closing(open_analytics(legacy_store)) as connection:
            create_views(legacy_store, connection)
            assert connection.execute(
                "SELECT rowid, Marketing_Airline_Network "
                "FROM raw_ontime_flights ORDER BY rowid"
            ).fetchall() == [(10, None), (20, None), (21, None)]

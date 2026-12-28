import pytest
from conftest import SharedFolder, refuse_shared_source

from flightdelay.ingestion.on_time.services import collect_flights
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.errors import DataValidationError
from flightdelay.storage.store import Store


class TestCollectors:
    @pytest.fixture
    def collected_flights(
        self, store: Store, shared_folder: SharedFolder, flight_partition: Partition
    ) -> Store:
        collect_flights(store, shared_folder.open, flight_partition)
        return store

    @pytest.fixture
    def damaged_download(
        self, collected_flights: Store, flight_partition: Partition
    ) -> Store:
        record = collected_flights.manifest.get(flight_partition)
        assert record is not None
        collected_flights.resolve(record.raw.relative_path).write_bytes(b"truncated")
        return collected_flights

    def test_load_write_and_rerun(
        self,
        collected_flights: Store,
        flight_partition: Partition,
    ) -> None:
        record = collect_flights(
            collected_flights, refuse_shared_source, flight_partition
        )
        assert record.rows == 3
        assert record.legacy_rows == 0
        assert collected_flights.is_complete(flight_partition)

    def test_rerun_repairs_truncated_new_download(
        self,
        damaged_download: Store,
        shared_folder: SharedFolder,
        flight_partition: Partition,
    ) -> None:
        record = collect_flights(damaged_download, shared_folder.open, flight_partition)
        assert record.rows == 3
        assert damaged_download.is_complete(flight_partition)
        assert len(damaged_download.manifest.records(Dataset.FLIGHTS)) == 1

    def test_migrated_ids_are_not_overwritten_by_download(
        self,
        published_flights: Store,
        flight_partition: Partition,
    ) -> None:
        with pytest.raises(DataValidationError, match="legacy IDs"):
            collect_flights(
                published_flights, refuse_shared_source, flight_partition, force=True
            )

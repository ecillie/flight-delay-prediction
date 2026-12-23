import pytest

from flightdelay.ingestion.common.domain import Downloader
from flightdelay.ingestion.on_time.services import collect_flights
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.errors import DataValidationError
from flightdelay.storage.store import Store


class TestCollectors:
    @pytest.fixture
    def collected_flights(
        self, store: Store, bts_downloader: Downloader, flight_partition: Partition
    ) -> Store:
        collect_flights(store, bts_downloader, flight_partition)
        return store

    @pytest.fixture
    def damaged_download(
        self, collected_flights: Store, flight_partition: Partition
    ) -> Store:
        record = collected_flights.manifest.get(flight_partition)
        assert record is not None
        collected_flights.resolve(record.raw.relative_path).write_bytes(b"truncated")
        return collected_flights

    def test_download_write_and_rerun(
        self,
        collected_flights: Store,
        invalid_downloader: Downloader,
        flight_partition: Partition,
    ) -> None:
        record = collect_flights(
            collected_flights, invalid_downloader, flight_partition
        )
        assert record.rows == 3
        assert record.legacy_rows == 0
        assert collected_flights.is_complete(flight_partition)

    def test_rerun_repairs_truncated_new_download(
        self,
        damaged_download: Store,
        bts_downloader: Downloader,
        flight_partition: Partition,
    ) -> None:
        record = collect_flights(damaged_download, bts_downloader, flight_partition)
        assert record.rows == 3
        assert damaged_download.is_complete(flight_partition)
        assert len(damaged_download.manifest.records(Dataset.FLIGHTS)) == 1

    def test_migrated_ids_are_not_overwritten_by_download(
        self,
        published_flights: Store,
        invalid_downloader: Downloader,
        flight_partition: Partition,
    ) -> None:
        with pytest.raises(DataValidationError, match="legacy IDs"):
            collect_flights(
                published_flights, invalid_downloader, flight_partition, force=True
            )

import pytest

from flightdelay.ingestion.airports.services import collect_airports
from flightdelay.ingestion.common.domain import Downloader
from flightdelay.ingestion.on_time.services import collect_flights
from flightdelay.storage.domain import Partition
from flightdelay.storage.store import Store


class TestCollectors:
    @pytest.fixture
    def collected_flights(
        self, store: Store, bts_downloader: Downloader, flight_partition: Partition
    ) -> Store:
        collect_flights(store, bts_downloader, flight_partition)
        return store

    def test_airports_follow_committed_flights(
        self, collected_flights: Store, airport_downloader: Downloader
    ) -> None:
        record = collect_airports(collected_flights, airport_downloader)
        assert record.rows == 2

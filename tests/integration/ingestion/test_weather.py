import json

from flightdelay.ingestion.common.domain import Downloader
from flightdelay.ingestion.weather.services import collect_weather
from flightdelay.storage.domain import Partition
from flightdelay.storage.store import Store


class TestCollectors:
    def test_weather_preserves_timezone_and_skips_completed(
        self,
        store: Store,
        weather_downloader: Downloader,
        invalid_downloader: Downloader,
        weather_partition: Partition,
    ) -> None:
        record = collect_weather(
            store, weather_downloader, weather_partition, 33.6, -84.4
        )
        repeat = collect_weather(
            store, invalid_downloader, weather_partition, 33.6, -84.4
        )
        assert record == repeat
        assert record.rows == 8760
        assert record.expected_rows == 8760
        assert json.loads(record.provenance_json)["timezone"] == "America/New_York"

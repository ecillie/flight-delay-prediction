import json
import os
from dataclasses import dataclass, field

import pandas as pd
import pytest
import requests

from flightdelay.ingestion.airports.services import collect_airports
from flightdelay.ingestion.common.domain import Downloader, RequestParams
from flightdelay.ingestion.common.run import Failure, RunReport
from flightdelay.ingestion.weather.backfill import collect_missing_weather
from flightdelay.ingestion.weather.services import collect_weather
from flightdelay.storage.analytics import compact_weather
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.errors import MissingDatasetError
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store

ATL_LATITUDE = 33.6
JFK_LATITUDE = 40.6

type Request = tuple[float, int]


@dataclass(slots=True, kw_only=True, frozen=True)
class YearlyWeatherDownloader:
    body: dict[str, object]
    unavailable: frozenset[Request] = frozenset()
    requests: list[Request] = field(default_factory=list)

    def fetch(self, url: str, params: RequestParams | None = None) -> bytes:
        assert params is not None
        year = int(str(params["start_date"])[:4])
        request = (float(params["latitude"]), year)
        self.requests.append(request)
        if request in self.unavailable:
            raise requests.HTTPError("service unavailable")
        times = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
        hourly = self.body["hourly"]
        assert isinstance(hourly, dict)
        columns = {name: [1.0] * len(times) for name in hourly}
        columns["time"] = times.strftime("%Y-%m-%dT%H:%M").tolist()
        return json.dumps(self.body | {"hourly": columns}).encode()


def read_yearly_record(store: Store, year: int) -> PartitionRecord | None:
    return store.manifest.get(Partition(dataset=Dataset.WEATHER_YEAR, year=year))


def read_source_keys(store: Store, year: int) -> set[str]:
    record = read_yearly_record(store, year)
    assert record is not None
    return set(json.loads(record.provenance_json)["source_generations"])


@pytest.fixture
def airport_store(published_flights: Store, airport_downloader: Downloader) -> Store:
    collect_airports(published_flights, airport_downloader)
    return published_flights


@pytest.fixture
def downloader(weather_body: dict[str, object]) -> YearlyWeatherDownloader:
    return YearlyWeatherDownloader(body=weather_body)


@pytest.fixture
def atl_failing_downloader(
    weather_body: dict[str, object],
) -> YearlyWeatherDownloader:
    return YearlyWeatherDownloader(
        body=weather_body, unavailable=frozenset({(ATL_LATITUDE, 2023)})
    )


@pytest.fixture
def jfk_failing_downloader(
    weather_body: dict[str, object],
) -> YearlyWeatherDownloader:
    return YearlyWeatherDownloader(
        body=weather_body, unavailable=frozenset({(JFK_LATITUDE, 2023)})
    )


@pytest.fixture
def atl_store(
    airport_store: Store,
    downloader: YearlyWeatherDownloader,
    weather_partition: Partition,
) -> Store:
    collect_weather(airport_store, downloader, weather_partition, ATL_LATITUDE, -84.4)
    downloader.requests.clear()
    return airport_store


@pytest.fixture
def stale_yearly_store(atl_store: Store) -> Store:
    compact_weather(atl_store, 2023)
    return atl_store


@pytest.fixture
def interrupted_store(
    stale_yearly_store: Store, downloader: YearlyWeatherDownloader
) -> Store:
    partition = Partition(dataset=Dataset.WEATHER, year=2023, airport="JFK")
    collect_weather(stale_yearly_store, downloader, partition, JFK_LATITUDE, -73.7)
    downloader.requests.clear()
    return stale_yearly_store


@pytest.fixture
def complete_store(airport_store: Store, downloader: YearlyWeatherDownloader) -> Store:
    collect_missing_weather(airport_store, downloader, (2023,), ())
    downloader.requests.clear()
    return airport_store


@pytest.fixture
def damaged_store(complete_store: Store, weather_partition: Partition) -> Store:
    record = complete_store.manifest.get(weather_partition)
    assert record is not None
    path = complete_store.resolve(record.raw.relative_path)
    stat = path.stat()
    path.write_bytes(bytes(stat.st_size))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    return complete_store


class TestCollectMissingWeather:
    def test_requests_only_missing_pairs(
        self, atl_store: Store, downloader: YearlyWeatherDownloader
    ) -> None:
        report = collect_missing_weather(atl_store, downloader, (2023, 2024), ())
        assert downloader.requests == [
            (JFK_LATITUDE, 2023),
            (ATL_LATITUDE, 2024),
            (JFK_LATITUDE, 2024),
        ]
        assert report == RunReport(
            already_complete=("weather/2023/ATL",),
            collected=(
                "weather/2023/JFK",
                "weather_year/2023",
                "weather/2024/ATL",
                "weather/2024/JFK",
                "weather_year/2024",
            ),
        )

    def test_reports_failure_and_collects_the_rest(
        self,
        airport_store: Store,
        atl_failing_downloader: YearlyWeatherDownloader,
    ) -> None:
        report = collect_missing_weather(
            airport_store, atl_failing_downloader, (2023, 2024), ()
        )
        assert report.failed == (
            Failure(label="weather/2023/ATL", reason="service unavailable"),
        )
        assert report.collected == (
            "weather/2023/JFK",
            "weather/2024/ATL",
            "weather/2024/JFK",
            "weather_year/2024",
        )
        assert read_yearly_record(airport_store, 2023) is None

    def test_failed_airport_leaves_yearly_file_alone(
        self,
        stale_yearly_store: Store,
        jfk_failing_downloader: YearlyWeatherDownloader,
    ) -> None:
        before = read_yearly_record(stale_yearly_store, 2023)
        report = collect_missing_weather(
            stale_yearly_store, jfk_failing_downloader, (2023,), ()
        )
        assert report.has_failures
        assert read_yearly_record(stale_yearly_store, 2023) == before

    def test_rebuilds_yearly_file_after_interrupted_run(
        self, interrupted_store: Store, downloader: YearlyWeatherDownloader
    ) -> None:
        report = collect_missing_weather(interrupted_store, downloader, (2023,), ())
        assert downloader.requests == []
        assert report.collected == ("weather_year/2023",)
        assert read_source_keys(interrupted_store, 2023) == {"2023/ATL", "2023/JFK"}

    def test_leaves_current_yearly_file(
        self, complete_store: Store, downloader: YearlyWeatherDownloader
    ) -> None:
        before = read_yearly_record(complete_store, 2023)
        report = collect_missing_weather(complete_store, downloader, (2023,), ())
        assert downloader.requests == []
        assert report == RunReport(
            already_complete=(
                "weather/2023/ATL",
                "weather/2023/JFK",
                "weather_year/2023",
            )
        )
        assert read_yearly_record(complete_store, 2023) == before

    def test_reports_yearly_file_failure(
        self, damaged_store: Store, downloader: YearlyWeatherDownloader
    ) -> None:
        report = collect_missing_weather(damaged_store, downloader, (2023, 2024), ())
        assert [failure.label for failure in report.failed] == ["weather_year/2023"]
        assert "checksum mismatch" in report.failed[0].reason
        assert "weather_year/2024" in report.collected

    def test_skips_current_year(
        self, airport_store: Store, downloader: YearlyWeatherDownloader
    ) -> None:
        report = collect_missing_weather(airport_store, downloader, (), (2026,))
        assert downloader.requests == []
        assert report == RunReport(skipped=("weather_year/2026",))

    def test_requires_stored_airports(
        self, store: Store, downloader: YearlyWeatherDownloader
    ) -> None:
        with pytest.raises(MissingDatasetError):
            collect_missing_weather(store, downloader, (2023,), ())

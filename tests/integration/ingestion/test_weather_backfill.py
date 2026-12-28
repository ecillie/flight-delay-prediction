import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from shutil import rmtree

import pandas as pd
import pytest
import requests
from conftest import SharedFolder, refuse_shared_source

from flightdelay.ingestion.airports.services import collect_airports
from flightdelay.ingestion.common.domain import Downloader, RequestParams
from flightdelay.ingestion.common.run import Failure, RunReport
from flightdelay.ingestion.weather.backfill import collect_missing_weather
from flightdelay.ingestion.weather.services import collect_weather
from flightdelay.storage.analytics import compact_weather
from flightdelay.storage.domain import BatchPair, Dataset, Partition
from flightdelay.storage.errors import MissingDatasetError
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store

ATL_LATITUDE = 33.6
JFK_LATITUDE = 40.6

type Request = tuple[float, int]
type Period = tuple[str, str]


@dataclass(slots=True, kw_only=True, frozen=True)
class YearlyWeatherDownloader:
    body: dict[str, object]
    unavailable: frozenset[Request] = frozenset()
    requests: list[Request] = field(default_factory=list)
    periods: list[Period] = field(default_factory=list)

    def fetch(self, url: str, params: RequestParams | None = None) -> bytes:
        assert params is not None
        year = int(str(params["start_date"])[:4])
        request = (float(params["latitude"]), year)
        self.requests.append(request)
        period = (str(params["start_date"]), str(params["end_date"]))
        self.periods.append(period)
        if request in self.unavailable:
            raise requests.HTTPError("service unavailable")
        times = pd.date_range(period[0], f"{period[1]} 23:00", freq="h")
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
def airport_store(
    store: Store,
    airport_downloader: Downloader,
    shared_folder: SharedFolder,
) -> Store:
    collect_airports(store, airport_downloader, shared_folder.open)
    return store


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
    collect_missing_weather(
        airport_store, downloader, refuse_shared_source, (2023,), (), current_year=2026
    )
    downloader.requests.clear()
    downloader.periods.clear()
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
        report = collect_missing_weather(
            atl_store,
            downloader,
            refuse_shared_source,
            (2023, 2024),
            (),
            current_year=2026,
        )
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
            airport_store,
            atl_failing_downloader,
            refuse_shared_source,
            (2023, 2024),
            (),
            current_year=2026,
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
            stale_yearly_store,
            jfk_failing_downloader,
            refuse_shared_source,
            (2023,),
            (),
            current_year=2026,
        )
        assert report.has_failures
        assert read_yearly_record(stale_yearly_store, 2023) == before

    def test_rebuilds_yearly_file_after_interrupted_run(
        self, interrupted_store: Store, downloader: YearlyWeatherDownloader
    ) -> None:
        report = collect_missing_weather(
            interrupted_store,
            downloader,
            refuse_shared_source,
            (2023,),
            (),
            current_year=2026,
        )
        assert downloader.requests == []
        assert report.collected == ("weather_year/2023",)
        assert read_source_keys(interrupted_store, 2023) == {"2023/ATL", "2023/JFK"}

    def test_leaves_current_yearly_file(
        self, complete_store: Store, downloader: YearlyWeatherDownloader
    ) -> None:
        before = read_yearly_record(complete_store, 2023)
        report = collect_missing_weather(
            complete_store,
            downloader,
            refuse_shared_source,
            (2023,),
            (),
            current_year=2026,
        )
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
        report = collect_missing_weather(
            damaged_store,
            downloader,
            refuse_shared_source,
            (2023, 2024),
            (),
            current_year=2026,
        )
        assert [failure.label for failure in report.failed] == ["weather_year/2023"]
        assert "checksum mismatch" in report.failed[0].reason
        assert "weather_year/2024" in report.collected

    @pytest.mark.parametrize(
        ("years", "skipped_years", "current_year"),
        [
            pytest.param((), (2027,), 2026, id="future-year"),
            pytest.param((2024,), (), 2024, id="current-year-not-published"),
        ],
    )
    def test_skips_year_without_requests(
        self,
        airport_store: Store,
        downloader: YearlyWeatherDownloader,
        shared_folder: SharedFolder,
        years: tuple[int, ...],
        skipped_years: tuple[int, ...],
        current_year: int,
    ) -> None:
        report = collect_missing_weather(
            airport_store,
            downloader,
            shared_folder.open,
            years,
            skipped_years,
            current_year=current_year,
        )
        label = f"weather_year/{(years + skipped_years)[0]}"
        assert downloader.requests == []
        assert report == RunReport(skipped=(label,))

    def test_requires_stored_airports(
        self, store: Store, downloader: YearlyWeatherDownloader
    ) -> None:
        with pytest.raises(MissingDatasetError):
            collect_missing_weather(
                store, downloader, refuse_shared_source, (2023,), (), current_year=2026
            )


@pytest.fixture
def march_store(
    airport_store: Store,
    shared_folder: SharedFolder,
    marketing_frame: pd.DataFrame,
) -> Store:
    shared_folder.publish(marketing_frame, month=3)
    return airport_store


@pytest.fixture
def local_only_store(
    airport_store: Store,
    flight_partition: Partition,
    flight_pair: BatchPair,
    shared_folder: SharedFolder,
    marketing_frame: pd.DataFrame,
) -> Store:
    airport_store.publish(
        flight_partition, (flight_pair,), provenance={"source": "fixture"}
    )
    rmtree(Path(shared_folder.options.months_path).joinpath("year=2023"))
    shared_folder.publish(marketing_frame, year=2024)
    return airport_store


@pytest.fixture
def partial_store(
    airport_store: Store,
    downloader: YearlyWeatherDownloader,
    shared_folder: SharedFolder,
) -> Store:
    collect_missing_weather(
        airport_store,
        downloader,
        shared_folder.open,
        (2023,),
        (),
        current_year=2023,
    )
    downloader.requests.clear()
    downloader.periods.clear()
    return airport_store


def read_yearly_hours(store: Store) -> pd.DataFrame:
    record = read_yearly_record(store, 2023)
    assert record is not None
    path = store.resolve(record.cleaned.relative_path)
    return pd.read_parquet(path, columns=["airport_code", "weather_datetime"])


class TestCollectCurrentYear:
    @pytest.mark.parametrize(
        ("store_name", "last_day", "hours"),
        [
            pytest.param("airport_store", "2023-01-31", 744, id="january"),
            pytest.param("march_store", "2023-03-31", 2160, id="latest-month"),
        ],
    )
    def test_collects_through_latest_published_month(
        self,
        request: pytest.FixtureRequest,
        downloader: YearlyWeatherDownloader,
        shared_folder: SharedFolder,
        store_name: str,
        last_day: str,
        hours: int,
    ) -> None:
        store = request.getfixturevalue(store_name)
        report = collect_missing_weather(
            store,
            downloader,
            shared_folder.open,
            (2023,),
            (),
            current_year=2023,
        )
        assert downloader.periods == [("2023-01-01", last_day)] * 2
        assert report == RunReport(
            collected=("weather/2023/ATL", "weather/2023/JFK", "weather_year/2023")
        )
        assert len(read_yearly_hours(store)) == 2 * hours

    def test_second_run_requests_nothing(
        self,
        partial_store: Store,
        downloader: YearlyWeatherDownloader,
        shared_folder: SharedFolder,
    ) -> None:
        report = collect_missing_weather(
            partial_store,
            downloader,
            shared_folder.open,
            (2023,),
            (),
            current_year=2023,
        )
        assert downloader.requests == []
        assert report == RunReport(
            already_complete=(
                "weather/2023/ATL",
                "weather/2023/JFK",
                "weather_year/2023",
            )
        )

    def test_local_flights_do_not_publish_a_year(
        self,
        local_only_store: Store,
        downloader: YearlyWeatherDownloader,
        shared_folder: SharedFolder,
    ) -> None:
        report = collect_missing_weather(
            local_only_store,
            downloader,
            shared_folder.open,
            (2023,),
            (),
            current_year=2023,
        )
        assert downloader.requests == []
        assert report == RunReport(skipped=("weather_year/2023",))

    def test_ended_year_finishes_partial_partitions(
        self, partial_store: Store, downloader: YearlyWeatherDownloader
    ) -> None:
        report = collect_missing_weather(
            partial_store,
            downloader,
            refuse_shared_source,
            (2023,),
            (),
            current_year=2024,
        )
        hours = read_yearly_hours(partial_store)
        assert downloader.periods == [("2023-02-01", "2023-12-31")] * 2
        assert report.collected == (
            "weather/2023/ATL",
            "weather/2023/JFK",
            "weather_year/2023",
        )
        assert len(hours) == 2 * 8760
        assert not hours.duplicated().any()

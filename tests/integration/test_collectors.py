from collections.abc import Generator
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import date

import pandas as pd
import pytest

from flightdelay.ingestion.weather.schemas import WeatherResponse
from flightdelay.ingestion.weather.transforms import prepare_weather_batches
from flightdelay.storage.analytics import (
    committed_records,
    compact_weather,
    create_views,
    open_analytics,
)
from flightdelay.storage.domain import BatchPair, Dataset, Partition
from flightdelay.storage.errors import DataValidationError, PartitionError
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store


class TestWeatherValidation:
    @pytest.fixture
    def leap_pairs(self, weather_body: dict[str, object]) -> Generator[BatchPair]:
        response = WeatherResponse.model_validate(weather_body)
        values = {
            name: [1.0] * 8784 for name in response.hourly.model_dump(exclude={"time"})
        }
        values["time"] = (
            pd.date_range("2024-01-01", periods=8784, freq="h")
            .strftime("%Y-%m-%dT%H:%M")
            .tolist()
        )
        payload = WeatherResponse.model_validate({"hourly": values})
        partition = Partition(dataset=Dataset.WEATHER, year=2024, airport="ATL")
        return prepare_weather_batches(payload, partition, 33.6, -84.4, 25000)

    def test_leap_year_requires_and_keeps_all_hours(
        self, store: Store, leap_pairs: Generator[BatchPair]
    ) -> None:
        record = store.publish(
            Partition(dataset=Dataset.WEATHER, year=2024, airport="ATL"),
            leap_pairs,
            provenance={},
        )
        assert record.rows == record.expected_rows == 8784

    @pytest.fixture(
        params=[
            pytest.param("missing", id="missing-hour"),
            pytest.param("duplicate", id="duplicate-hour"),
        ]
    )
    def invalid_pairs(
        self,
        request: pytest.FixtureRequest,
        weather_body: dict[str, object],
        weather_partition: Partition,
    ) -> Generator[BatchPair]:
        response = WeatherResponse.model_validate(weather_body)
        values = response.hourly.model_dump()
        if request.param == "missing":
            values = {key: value[:-1] for key, value in values.items()}
        if request.param == "duplicate":
            times = list(values["time"])
            times[1] = times[0]
            values["time"] = times
        payload = WeatherResponse.model_validate({"hourly": values})
        return prepare_weather_batches(payload, weather_partition, 33.6, -84.4, 25000)

    def test_rejects_incomplete_or_duplicate_hours(
        self,
        store: Store,
        weather_partition: Partition,
        invalid_pairs: Generator[BatchPair],
    ) -> None:
        with pytest.raises(DataValidationError):
            store.publish(weather_partition, invalid_pairs, provenance={})
        assert not store.is_complete(weather_partition)


@dataclass(slots=True, kw_only=True, frozen=True)
class WeatherPublisher:
    store: Store
    partition: Partition
    body: dict[str, object]

    def publish(
        self, through: date | None, *, hours: int, today: date = date(2024, 6, 1)
    ) -> PartitionRecord:
        hourly = WeatherResponse.model_validate(self.body).hourly.model_dump()
        payload = WeatherResponse.model_validate(
            {"hourly": {name: column[:hours] for name, column in hourly.items()}}
        )
        pairs = prepare_weather_batches(
            payload, self.partition, 33.6, -84.4, self.store.options.batch_rows
        )
        return self.store.publish(
            self.partition,
            pairs,
            provenance={},
            through=through,
            today=today,
        )


class TestPartialWeather:
    march_end = date(2023, 3, 31)
    april_end = date(2023, 4, 30)
    march_hours = 2160
    april_hours = 2880
    year_hours = 8760

    @pytest.fixture
    def publisher(
        self,
        store: Store,
        weather_partition: Partition,
        weather_body: dict[str, object],
    ) -> WeatherPublisher:
        return WeatherPublisher(
            store=store, partition=weather_partition, body=weather_body
        )

    @pytest.fixture
    def through_march(self, publisher: WeatherPublisher) -> PartitionRecord:
        return publisher.publish(self.march_end, hours=self.march_hours)

    @pytest.fixture
    def full_year(self, publisher: WeatherPublisher) -> PartitionRecord:
        return publisher.publish(None, hours=self.year_hours)

    def test_stores_hours_through_past_date(
        self, publisher: WeatherPublisher, through_march: PartitionRecord
    ) -> None:
        store, partition = publisher.store, publisher.partition
        assert through_march.rows == self.march_hours
        assert through_march.expected_rows == self.year_hours
        assert store.is_complete(partition, self.march_end)
        assert not store.is_complete(partition, date(2023, 4, 1))
        assert not store.is_complete(partition)

    @pytest.mark.parametrize(
        ("through", "hours", "today"),
        [
            pytest.param(march_end, march_hours, march_end, id="ends-today"),
            pytest.param(march_end, march_hours, date(2023, 3, 1), id="ends-later"),
            pytest.param(None, year_hours, date(2023, 12, 31), id="year-unfinished"),
        ],
    )
    def test_refuses_end_date_not_in_past(
        self,
        publisher: WeatherPublisher,
        through: date | None,
        hours: int,
        today: date,
    ) -> None:
        with pytest.raises(DataValidationError):
            publisher.publish(through, hours=hours, today=today)
        assert publisher.store.manifest.get(publisher.partition) is None

    @pytest.fixture
    def current_year(self) -> Partition:
        return Partition(dataset=Dataset.WEATHER, year=date.today().year, airport="ATL")

    def test_default_today_refuses_current_date(
        self, store: Store, current_year: Partition
    ) -> None:
        with pytest.raises(DataValidationError):
            store.publish(current_year, (), provenance={}, through=date.today())
        assert store.manifest.get(current_year) is None

    @pytest.mark.parametrize(
        ("through", "hours"),
        [
            pytest.param(march_end, march_hours - 1, id="missing-hour"),
            pytest.param(march_end, march_hours + 1, id="extra-hour"),
            pytest.param(None, march_hours, id="no-end-date"),
        ],
    )
    def test_refuses_hours_not_matching_period(
        self, publisher: WeatherPublisher, through: date | None, hours: int
    ) -> None:
        with pytest.raises(DataValidationError):
            publisher.publish(through, hours=hours)
        assert publisher.store.manifest.get(publisher.partition) is None

    @pytest.mark.parametrize(
        "through",
        [
            pytest.param(date(2022, 12, 31), id="earlier-year"),
            pytest.param(date(2024, 1, 1), id="later-year"),
        ],
    )
    def test_refuses_end_date_outside_year(
        self, publisher: WeatherPublisher, through: date
    ) -> None:
        with pytest.raises(PartitionError):
            publisher.publish(through, hours=self.march_hours)
        with pytest.raises(PartitionError):
            publisher.store.is_complete(publisher.partition, through)

    def test_longer_period_replaces_shorter(
        self, publisher: WeatherPublisher, through_march: PartitionRecord
    ) -> None:
        extended = publisher.publish(self.april_end, hours=self.april_hours)
        assert extended.rows == self.april_hours
        assert extended.generation != through_march.generation
        assert publisher.store.manifest.get(publisher.partition) == extended

    @pytest.mark.parametrize(
        ("through", "hours"),
        [
            pytest.param(march_end, march_hours, id="same-period"),
            pytest.param(date(2023, 1, 31), 744, id="shorter-period"),
        ],
    )
    def test_covered_period_changes_nothing(
        self,
        publisher: WeatherPublisher,
        through_march: PartitionRecord,
        through: date,
        hours: int,
    ) -> None:
        assert publisher.publish(through, hours=hours) == through_march

    def test_full_year_stays_complete(
        self, publisher: WeatherPublisher, full_year: PartitionRecord
    ) -> None:
        assert full_year.rows == full_year.expected_rows == self.year_hours
        assert publisher.store.is_complete(publisher.partition)
        assert publisher.store.is_complete(publisher.partition, self.march_end)


class TestWeatherCompaction:
    @pytest.fixture
    def compacted(
        self, published_weather: Store, weather_body: dict[str, object]
    ) -> Store:
        payload = WeatherResponse.model_validate(weather_body)
        partition = Partition(dataset=Dataset.WEATHER, year=2023, airport="JFK")
        pairs = prepare_weather_batches(
            payload, partition, 40.6, -73.7, published_weather.options.batch_rows
        )
        published_weather.publish(partition, pairs, provenance={})
        compact_weather(published_weather, 2023)
        return published_weather

    @pytest.fixture
    def updated(
        self,
        compacted: Store,
        weather_body: dict[str, object],
        weather_partition: Partition,
    ) -> Store:
        payload = WeatherResponse.model_validate(weather_body)
        hourly = payload.hourly.model_dump()
        hourly["temperature_2m"] = [77.0, *hourly["temperature_2m"][1:]]
        payload = WeatherResponse.model_validate({"hourly": hourly})
        pairs = prepare_weather_batches(
            payload, weather_partition, 33.6, -84.4, compacted.options.batch_rows
        )
        compacted.publish(weather_partition, pairs, provenance={}, force=True)
        return compacted

    def test_compaction_preserves_rows_without_double_counting(
        self, compacted: Store
    ) -> None:
        with closing(open_analytics(compacted)) as connection:
            create_views(compacted, connection)
            assert connection.execute(
                "SELECT COUNT(*) FROM weather_hourly"
            ).fetchone() == (17520,)
        assert len(compacted.manifest.records(Dataset.WEATHER_YEAR)) == 1

    def test_updated_airport_invalidates_compacted_snapshot(
        self, updated: Store
    ) -> None:
        with closing(open_analytics(updated)) as connection:
            create_views(updated, connection)
            assert connection.execute(
                "SELECT COUNT(*) FROM weather_hourly"
            ).fetchone() == (17520,)
            assert connection.execute(
                "SELECT temperature_2m FROM weather_hourly "
                "WHERE airport_code='ATL' ORDER BY weather_datetime LIMIT 1"
            ).fetchone() == (77.0,)
        assert all(
            record.dataset == Dataset.WEATHER
            for record in committed_records(updated, Dataset.WEATHER)
        )

    def test_compaction_rerun_is_idempotent(self, compacted: Store) -> None:
        before = compacted.manifest.get(
            Partition(dataset=Dataset.WEATHER_YEAR, year=2023)
        )
        assert compact_weather(compacted, 2023) == before

    def test_compaction_aligns_multiple_arrow_batches(self, compacted: Store) -> None:
        bounded = replace(
            compacted, options=replace(compacted.options, batch_rows=5000)
        )
        result = compact_weather(bounded, 2023, force=True)
        assert result.rows == 17520
        with closing(open_analytics(bounded)) as connection:
            create_views(bounded, connection)
            assert connection.execute(
                "SELECT COUNT(*) FROM weather_hourly"
            ).fetchone() == (17520,)

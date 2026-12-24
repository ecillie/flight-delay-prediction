import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date

import pandas as pd
import pyarrow.parquet as pq
import pytest

from flightdelay.ingestion.common.domain import Downloader, RequestParams
from flightdelay.ingestion.weather.services import collect_weather
from flightdelay.storage.domain import Partition
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store, audit_record


@dataclass(slots=True, kw_only=True, frozen=True)
class RangeDownloader:
    reading: float = 1.0
    offset: int = -18000
    requests: list[tuple[str, str]] = field(default_factory=list)

    def fetch(self, url: str, params: RequestParams | None = None) -> bytes:
        assert params is not None
        start, end = str(params["start_date"]), str(params["end_date"])
        self.requests.append((start, end))
        times = pd.date_range(start, f"{end} 23:00", freq="h")
        hourly: dict[str, object] = {
            name: [self.reading] * len(times)
            for name in str(params["hourly"]).split(",")
        }
        hourly["time"] = times.strftime("%Y-%m-%dT%H:%M").tolist()
        return json.dumps(
            {"hourly": hourly, "utc_offset_seconds": self.offset}
        ).encode()


@dataclass(slots=True, kw_only=True, frozen=True)
class Collector:
    store: Store
    partition: Partition

    def collect(
        self,
        downloader: RangeDownloader,
        through: date | None,
        *,
        force: bool = False,
    ) -> PartitionRecord:
        return collect_weather(
            self.store,
            downloader,
            self.partition,
            33.6,
            -84.4,
            force=force,
            through=through,
        )

    def read_column(self, relative_path: str, name: str) -> list[object]:
        path = self.store.resolve(relative_path)
        return pq.read_table(path).column(name).to_pylist()


def list_hours(through: str) -> list[str]:
    times = pd.date_range("2023-01-01", f"{through} 23:00", freq="h")
    return times.strftime("%Y-%m-%d %H:%M:%S").tolist()


def delete_raw(store: Store, record: PartitionRecord) -> None:
    store.resolve(record.raw.relative_path).unlink()


def delete_cleaned(store: Store, record: PartitionRecord) -> None:
    store.resolve(record.cleaned.relative_path).unlink()


def truncate_cleaned(store: Store, record: PartitionRecord) -> None:
    store.resolve(record.cleaned.relative_path).write_bytes(b"damaged")


def corrupt_checksum(store: Store, record: PartitionRecord) -> None:
    path = store.resolve(record.raw.relative_path)
    stat = path.stat()
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 0xFF
    path.write_bytes(bytes(content))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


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


class TestWeatherExtension:
    march_end = date(2023, 3, 31)
    april_end = date(2023, 4, 30)
    march_hours = 2160

    @pytest.fixture(
        params=[
            pytest.param(25_000, id="one-batch"),
            pytest.param(1_000, id="many-batches"),
        ]
    )
    def collector(
        self,
        request: pytest.FixtureRequest,
        store: Store,
        weather_partition: Partition,
    ) -> Collector:
        options = replace(store.options, batch_rows=request.param)
        return Collector(
            store=replace(store, options=options), partition=weather_partition
        )

    @pytest.fixture
    def through_march(self, collector: Collector) -> PartitionRecord:
        return collector.collect(RangeDownloader(), self.march_end)

    @pytest.fixture
    def later(self) -> RangeDownloader:
        return RangeDownloader(reading=2.0)

    @pytest.fixture
    def shifted(self) -> RangeDownloader:
        return RangeDownloader(reading=2.0, offset=-14400)

    @pytest.mark.parametrize(
        ("through", "end"),
        [
            pytest.param(april_end, "2023-04-30", id="later-month"),
            pytest.param(None, "2023-12-31", id="rest-of-year"),
        ],
    )
    def test_fetches_only_new_days_and_keeps_stored_values(
        self,
        collector: Collector,
        through_march: PartitionRecord,
        later: RangeDownloader,
        through: date | None,
        end: str,
    ) -> None:
        record = collector.collect(later, through)
        hours = list_hours(end)
        readings = [1.0] * self.march_hours
        readings += [2.0] * (len(hours) - self.march_hours)
        assert later.requests == [("2023-04-01", end)]
        assert record.rows == len(hours)
        for info in (record.raw, record.cleaned):
            times = collector.read_column(info.relative_path, "weather_datetime")
            values = collector.read_column(info.relative_path, "temperature_2m")
            assert times == hours
            assert values == readings
        provenance = json.loads(record.provenance_json)
        assert provenance["request"]["start_date"] == "2023-01-01"
        assert provenance["request"]["end_date"] == end
        assert provenance["utc_offset_seconds"] == -18000
        assert provenance["prior"] == json.loads(through_march.provenance_json)
        audit_record(collector.store, record)

    @pytest.fixture
    def through_april(
        self, collector: Collector, through_march: PartitionRecord
    ) -> PartitionRecord:
        return collector.collect(RangeDownloader(), self.april_end)

    @pytest.mark.usefixtures("through_april")
    def test_extends_a_merged_partition(
        self, collector: Collector, later: RangeDownloader
    ) -> None:
        record = collector.collect(later, date(2023, 5, 31))
        times = collector.read_column(record.cleaned.relative_path, "weather_datetime")
        assert later.requests == [("2023-05-01", "2023-05-31")]
        assert times == list_hours("2023-05-31")

    @pytest.mark.parametrize(
        "through",
        [
            pytest.param(march_end, id="same-end"),
            pytest.param(date(2023, 2, 28), id="earlier-end"),
        ],
    )
    def test_covered_end_date_requests_nothing(
        self,
        collector: Collector,
        through_march: PartitionRecord,
        later: RangeDownloader,
        through: date,
    ) -> None:
        assert collector.collect(later, through) == through_march
        assert later.requests == []

    @pytest.mark.parametrize(
        "damage",
        [
            pytest.param(delete_raw, id="missing-raw"),
            pytest.param(delete_cleaned, id="missing-cleaned"),
            pytest.param(truncate_cleaned, id="modified-cleaned"),
            pytest.param(corrupt_checksum, id="checksum-mismatch"),
        ],
    )
    def test_damaged_partial_partition_is_fetched_from_january(
        self,
        collector: Collector,
        through_march: PartitionRecord,
        later: RangeDownloader,
        damage: Callable[[Store, PartitionRecord], None],
    ) -> None:
        damage(collector.store, through_march)
        record = collector.collect(later, self.april_end)
        values = collector.read_column(record.cleaned.relative_path, "temperature_2m")
        assert later.requests == [("2023-01-01", "2023-04-30")]
        assert values == [2.0] * len(list_hours("2023-04-30"))
        audit_record(collector.store, record)

    @pytest.mark.usefixtures("through_march")
    def test_changed_offset_is_fetched_from_january(
        self, collector: Collector, shifted: RangeDownloader
    ) -> None:
        record = collector.collect(shifted, self.april_end)
        values = collector.read_column(record.cleaned.relative_path, "temperature_2m")
        provenance = json.loads(record.provenance_json)
        assert shifted.requests == [
            ("2023-04-01", "2023-04-30"),
            ("2023-01-01", "2023-04-30"),
        ]
        assert values == [2.0] * len(list_hours("2023-04-30"))
        assert provenance["utc_offset_seconds"] == -14400
        assert "prior" not in provenance

    @pytest.mark.usefixtures("through_march")
    def test_force_fetches_from_january(
        self, collector: Collector, later: RangeDownloader
    ) -> None:
        record = collector.collect(later, self.april_end, force=True)
        assert later.requests == [("2023-01-01", "2023-04-30")]
        assert record.rows == len(list_hours("2023-04-30"))

"""Behavior of the run range, weather years and outcome report."""

import json
from datetime import date

import pytest

from flightdelay.ingestion.common.run import (
    Failure,
    MalformedMonthError,
    Month,
    ReversedRangeError,
    RunOptions,
    RunRangeError,
    RunReport,
    create_run_range,
    format_label,
)
from flightdelay.storage.domain import Dataset, Partition


@pytest.fixture
def today() -> date:
    return date(2026, 3, 15)


class TestMonths:
    @pytest.mark.parametrize(
        ("run_date", "last"),
        [
            pytest.param(date(2026, 3, 15), "2026-02", id="mid-month"),
            pytest.param(date(2026, 1, 1), "2025-12", id="january"),
            pytest.param(date(2026, 3, 31), "2026-02", id="month-end"),
        ],
    )
    def test_default_range(self, run_date: date, last: str) -> None:
        months = create_run_range(None, None, run_date).months

        assert str(months[0]) == "2023-01"
        assert str(months[-1]) == last

    def test_given_range_is_inclusive_across_years(self, today: date) -> None:
        months = create_run_range("2024-11", "2025-02", today).months

        assert list(map(str, months)) == ["2024-11", "2024-12", "2025-01", "2025-02"]

    def test_single_month(self, today: date) -> None:
        months = create_run_range("2024-05", "2024-05", today).months

        assert months == (Month(year=2024, month=5),)

    def test_options_override_default_start(self, today: date) -> None:
        options = RunOptions(first_month=Month(year=2025, month=12))

        months = create_run_range(None, None, today, options=options).months

        assert list(map(str, months)) == ["2025-12", "2026-01", "2026-02"]

    def test_months_are_ordered(self) -> None:
        assert Month(year=2023, month=12) < Month(year=2024, month=1)


class TestRefusals:
    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("", id="empty"),
            pytest.param("2024", id="year-only"),
            pytest.param("2024-1", id="one-digit"),
            pytest.param("2024-00", id="month-zero"),
            pytest.param("2024-13", id="month-thirteen"),
            pytest.param("2024-01-01", id="full-date"),
            pytest.param("2024/01", id="slash"),
        ],
    )
    @pytest.mark.parametrize("position", ["start", "end"])
    def test_malformed_month(self, text: str, position: str, today: date) -> None:
        bounds: dict[str, str | None] = {"start": None, "end": None} | {position: text}

        with pytest.raises(MalformedMonthError, match="expected YYYY-MM") as refusal:
            create_run_range(bounds["start"], bounds["end"], today)

        assert refusal.value.text == text

    @pytest.mark.parametrize(
        ("start", "end"),
        [
            pytest.param("2024-02", "2024-01", id="both-given"),
            pytest.param("2026-03", None, id="start-after-last-completed"),
            pytest.param(None, "2022-12", id="end-before-default-start"),
        ],
    )
    def test_reversed_range(
        self, start: str | None, end: str | None, today: date
    ) -> None:
        with pytest.raises(ReversedRangeError, match="is after end month"):
            create_run_range(start, end, today)

    def test_refusals_share_one_base(self, today: date) -> None:
        with pytest.raises(RunRangeError):
            create_run_range("soon", None, today)


class TestWeatherYears:
    @pytest.mark.parametrize(
        ("start", "end", "years", "skipped"),
        [
            pytest.param(None, None, (2023, 2024, 2025, 2026), (), id="default"),
            pytest.param("2024-06", "2024-07", (2024,), (), id="within-one-year"),
            pytest.param("2024-12", "2025-01", (2024, 2025), (), id="touches-two"),
            pytest.param("2026-01", "2026-02", (2026,), (), id="current-only"),
            pytest.param("2025-01", "2027-01", (2025, 2026), (2027,), id="future"),
            pytest.param("2027-01", "2028-01", (), (2027, 2028), id="only-future"),
        ],
    )
    def test_collected_and_skipped_years(
        self,
        start: str | None,
        end: str | None,
        years: tuple[int, ...],
        skipped: tuple[int, ...],
        today: date,
    ) -> None:
        run_range = create_run_range(start, end, today)

        assert run_range.weather_years == years
        assert run_range.skipped_years == skipped


@pytest.fixture
def flight_report() -> RunReport:
    return RunReport(
        collected=("flights/2025-12",),
        already_complete=("flights/2025-11",),
        not_published=("flights/2026-01",),
    )


@pytest.fixture
def weather_report() -> RunReport:
    return RunReport(
        collected=("weather/2025/ATL",),
        skipped=("weather/2026",),
        failed=(Failure(label="weather/2025/JFK", reason="timed out"),),
    )


class TestReport:
    def test_no_failures_without_failed_entries(self, flight_report: RunReport) -> None:
        assert not flight_report.has_failures

    def test_failed_entry_counts(self, weather_report: RunReport) -> None:
        assert weather_report.has_failures

    def test_combined_report_keeps_outcomes_apart(
        self, flight_report: RunReport, weather_report: RunReport
    ) -> None:
        combined = flight_report.combine(weather_report)

        assert combined.has_failures
        assert json.loads(json.dumps(combined.as_dict)) == {
            "collected": ["flights/2025-12", "weather/2025/ATL"],
            "already_complete": ["flights/2025-11"],
            "not_published": ["flights/2026-01"],
            "skipped": ["weather/2026"],
            "failed": [{"label": "weather/2025/JFK", "reason": "timed out"}],
        }

    @pytest.mark.parametrize(
        ("partition", "label"),
        [
            pytest.param(
                Partition(dataset=Dataset.FLIGHTS, year=2026, month=1),
                "flights/2026-01",
                id="flights",
            ),
            pytest.param(
                Partition(dataset=Dataset.WEATHER, year=2025, airport="ATL"),
                "weather/2025/ATL",
                id="weather",
            ),
        ],
    )
    def test_partition_label(self, partition: Partition, label: str) -> None:
        assert format_label(partition) == label

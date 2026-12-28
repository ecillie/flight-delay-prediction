"""Collect missing airport weather and rebuild out-of-date yearly weather files."""

import calendar
import logging
import sqlite3
from datetime import date
from functools import reduce

import duckdb
import pyarrow as pa

from flightdelay.ingestion.airports.services import airport_coordinates
from flightdelay.ingestion.common.domain import Downloader
from flightdelay.ingestion.common.run import (
    Failure,
    RunReport,
    format_label,
    parse_month,
)
from flightdelay.ingestion.on_time.shared import SharedOpener
from flightdelay.ingestion.weather.services import collect_weather
from flightdelay.storage.analytics import compact_weather
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.store import Store

logger = logging.getLogger(__name__)

PARTITION_ERRORS = (
    OSError,
    RuntimeError,
    ValueError,
    sqlite3.Error,
    duckdb.Error,
    pa.ArrowException,
)


def report_failure(label: str, error: Exception) -> RunReport:
    logger.warning("Weather %s failed: %s", label, error)
    return RunReport(failed=(Failure(label=label, reason=str(error)),))


def collect_airport_year(
    store: Store,
    downloader: Downloader,
    partition: Partition,
    latitude: float,
    longitude: float,
    *,
    through: date | None = None,
) -> RunReport:
    label = format_label(partition)
    try:
        if store.is_complete(partition, through):
            return RunReport(already_complete=(label,))
        collect_weather(
            store, downloader, partition, latitude, longitude, through=through
        )
    except PARTITION_ERRORS as error:
        return report_failure(label, error)
    return RunReport(collected=(label,))


def refresh_weather_year(store: Store, year: int) -> RunReport:
    partition = Partition(dataset=Dataset.WEATHER_YEAR, year=year)
    label = format_label(partition)
    try:
        prior = store.manifest.get(partition)
        record = compact_weather(store, year)
    except PARTITION_ERRORS as error:
        return report_failure(label, error)
    if prior is not None and prior.generation == record.generation:
        return RunReport(already_complete=(label,))
    return RunReport(collected=(label,))


def collect_weather_year(
    store: Store,
    downloader: Downloader,
    year: int,
    airports: tuple[tuple[str, float, float], ...],
    *,
    through: date | None = None,
) -> RunReport:
    outcomes = (
        collect_airport_year(
            store,
            downloader,
            Partition(dataset=Dataset.WEATHER, year=year, airport=code),
            latitude,
            longitude,
            through=through,
        )
        for code, latitude, longitude in airports
    )
    report = reduce(RunReport.combine, outcomes, RunReport())
    if report.has_failures or len(airports) == 0:
        return report
    return report.combine(refresh_weather_year(store, year))


def format_year_label(year: int) -> str:
    return format_label(Partition(dataset=Dataset.WEATHER_YEAR, year=year))


def find_published_through(open_source: SharedOpener, year: int) -> date | None:
    records = open_source().list_months(year)
    months = (parse_month(record.period) for record in records)
    latest = max((month.month for month in months if month.year == year), default=None)
    if latest is None:
        return None
    return date(year, latest, calendar.monthrange(year, latest)[1])


def collect_current_year(
    store: Store,
    downloader: Downloader,
    year: int,
    airports: tuple[tuple[str, float, float], ...],
    *,
    through: date | None,
) -> RunReport:
    if through is None:
        return RunReport(skipped=(format_year_label(year),))
    logger.info("Collecting weather %s through %s", year, through)
    return collect_weather_year(store, downloader, year, airports, through=through)


def collect_missing_weather(
    store: Store,
    downloader: Downloader,
    open_source: SharedOpener,
    years: tuple[int, ...],
    skipped_years: tuple[int, ...],
    *,
    current_year: int,
) -> RunReport:
    airports = airport_coordinates(store)
    through = (
        find_published_through(open_source, current_year)
        if current_year in years
        else None
    )
    outcomes = (
        collect_current_year(store, downloader, year, airports, through=through)
        if year == current_year
        else collect_weather_year(store, downloader, year, airports)
        for year in years
    )
    report = reduce(RunReport.combine, outcomes, RunReport())
    skipped = tuple(map(format_year_label, skipped_years))
    return report.combine(RunReport(skipped=skipped))

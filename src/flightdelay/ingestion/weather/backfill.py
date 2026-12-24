"""Collect missing airport weather and rebuild out-of-date yearly weather files."""

import logging
import sqlite3
from functools import reduce

import duckdb
import pyarrow as pa

from flightdelay.ingestion.airports.services import airport_coordinates
from flightdelay.ingestion.common.domain import Downloader
from flightdelay.ingestion.common.run import Failure, RunReport, format_label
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
) -> RunReport:
    label = format_label(partition)
    try:
        if store.is_complete(partition):
            return RunReport(already_complete=(label,))
        collect_weather(store, downloader, partition, latitude, longitude)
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
) -> RunReport:
    outcomes = (
        collect_airport_year(
            store,
            downloader,
            Partition(dataset=Dataset.WEATHER, year=year, airport=code),
            latitude,
            longitude,
        )
        for code, latitude, longitude in airports
    )
    report = reduce(RunReport.combine, outcomes, RunReport())
    if report.has_failures or len(airports) == 0:
        return report
    return report.combine(refresh_weather_year(store, year))


def collect_missing_weather(
    store: Store,
    downloader: Downloader,
    years: tuple[int, ...],
    skipped_years: tuple[int, ...],
) -> RunReport:
    airports = airport_coordinates(store)
    skipped = tuple(
        format_label(Partition(dataset=Dataset.WEATHER_YEAR, year=year))
        for year in skipped_years
    )
    outcomes = (
        collect_weather_year(store, downloader, year, airports) for year in years
    )
    return reduce(RunReport.combine, outcomes, RunReport(skipped=skipped))

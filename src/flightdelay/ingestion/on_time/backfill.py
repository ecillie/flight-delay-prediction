"""Collect every missing flight month of a range, reporting each month's outcome."""

import logging
from functools import reduce

import requests

from flightdelay.ingestion.common.domain import Downloader
from flightdelay.ingestion.common.run import Failure, Month, RunReport, format_label
from flightdelay.ingestion.on_time.services import collect_flights
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.store import Store

logger = logging.getLogger(__name__)


def collect_missing_flights(
    store: Store, downloader: Downloader, months: tuple[Month, ...]
) -> RunReport:
    reports = (collect_flight_month(store, downloader, month) for month in months)
    return reduce(RunReport.combine, reports, RunReport())


def collect_flight_month(
    store: Store, downloader: Downloader, month: Month
) -> RunReport:
    partition = Partition(dataset=Dataset.FLIGHTS, year=month.year, month=month.month)
    label = format_label(partition)
    try:
        if store.is_complete(partition):
            return RunReport(already_complete=(label,))
        collect_flights(store, downloader, partition)
    except Exception as error:
        return report_error(label, error)
    return RunReport(collected=(label,))


def is_unpublished(error: Exception) -> bool:
    if not isinstance(error, requests.HTTPError) or error.response is None:
        return False
    return error.response.status_code == requests.codes.not_found


def report_error(label: str, error: Exception) -> RunReport:
    if is_unpublished(error):
        logger.info("Not published yet: %s", label)
        return RunReport(not_published=(label,))
    logger.error("Failed to collect %s", label, exc_info=error)
    reason = f"{type(error).__name__}: {error}"
    return RunReport(failed=(Failure(label=label, reason=reason),))

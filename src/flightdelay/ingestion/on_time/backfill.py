"""Collect every missing flight month of a range, reporting each month's outcome."""

import logging
from functools import reduce

from flightdelay.ingestion.common.run import Failure, Month, RunReport, format_label
from flightdelay.ingestion.on_time.services import collect_flights
from flightdelay.ingestion.on_time.shared import MonthNotPublishedError, SharedOpener
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.store import Store

logger = logging.getLogger(__name__)


def collect_missing_flights(
    store: Store, open_source: SharedOpener, months: tuple[Month, ...]
) -> RunReport:
    reports = (collect_flight_month(store, open_source, month) for month in months)
    return reduce(RunReport.combine, reports, RunReport())


def collect_flight_month(
    store: Store, open_source: SharedOpener, month: Month
) -> RunReport:
    partition = Partition(dataset=Dataset.FLIGHTS, year=month.year, month=month.month)
    label = format_label(partition)
    try:
        if store.is_complete(partition):
            return RunReport(already_complete=(label,))
        collect_flights(store, open_source, partition)
    except Exception as error:
        return report_error(label, error)
    return RunReport(collected=(label,))


def report_error(label: str, error: Exception) -> RunReport:
    if isinstance(error, MonthNotPublishedError):
        logger.info("Not published yet: %s", label)
        return RunReport(not_published=(label,))
    logger.error("Failed to collect %s", label, exc_info=error)
    reason = f"{type(error).__name__}: {error}"
    return RunReport(failed=(Failure(label=label, reason=reason),))

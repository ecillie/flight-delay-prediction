"""Restore the state, collect what is missing, then save, upload and start the job."""

import argparse
import json
import logging
import os
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date
from enum import IntEnum, StrEnum, auto
from functools import cache, partial, reduce
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from flightdelay.databricks.delivery import deliver_store, open_state
from flightdelay.databricks.settings import is_upload_enabled
from flightdelay.ingestion.airports.services import collect_airports
from flightdelay.ingestion.common.domain import (
    Downloader,
    HttpDownloader,
    NetworkOptions,
)
from flightdelay.ingestion.common.run import (
    Failure,
    RunRange,
    RunRangeError,
    RunReport,
    create_run_range,
    format_label,
)
from flightdelay.ingestion.on_time.backfill import collect_missing_flights
from flightdelay.ingestion.on_time.shared import SharedOpener, open_shared_source
from flightdelay.ingestion.weather.backfill import collect_missing_weather
from flightdelay.log import (
    LoggingParser,
    add_debug_argument,
    configure_from,
    log_context,
    run_logged,
)
from flightdelay.storage.domain import Dataset, Partition, StorageOptions
from flightdelay.storage.store import Store, create_store

logger = logging.getLogger("flightdelay.ingestion.run_all")


class Source(StrEnum):
    FLIGHTS = auto()
    AIRPORTS = auto()
    WEATHER = auto()

    @property
    def label(self) -> str:
        if self == Source.AIRPORTS:
            return format_label(Partition(dataset=Dataset.AIRPORTS))
        return self.value


class ExitCode(IntEnum):
    SUCCESS = 0
    FAILURE = 1


@dataclass(slots=True, kw_only=True, frozen=True)
class CommandOptions:
    root: Path = StorageOptions().root
    source: Source | None = None
    start: str | None = None
    end: str | None = None
    first_copy: bool = False
    shared_root: Path | None = None

    @property
    def sources(self) -> tuple[Source, ...]:
        if self.source is None:
            return tuple(Source)
        return (self.source,)


@dataclass(slots=True, kw_only=True, frozen=True)
class CollectionOptions:
    run_range: RunRange
    sources: tuple[Source, ...] = tuple(Source)
    skipped: tuple[Source, ...] = ()


@dataclass(slots=True, kw_only=True, frozen=True)
class Collection:
    store: Store
    downloader: Downloader
    open_source: SharedOpener

    def run(self, options: CollectionOptions) -> RunReport:
        reports = (
            RunReport(skipped=(source.label,))
            if source in options.skipped
            else self.collect_source(source, options.run_range)
            for source in options.sources
        )
        return reduce(RunReport.combine, reports, RunReport())

    def collect_source(self, source: Source, run_range: RunRange) -> RunReport:
        handlers = {
            Source.FLIGHTS: self.flights,
            Source.AIRPORTS: self.airports,
            Source.WEATHER: self.weather,
        }
        with log_context("ingestion", source.value):
            try:
                return handlers[source](run_range)
            except Exception as error:
                logger.exception("Failed to collect %s", source.label)
                reason = f"{type(error).__name__}: {error}"
                return RunReport(failed=(Failure(label=source.label, reason=reason),))

    def flights(self, run_range: RunRange) -> RunReport:
        return collect_missing_flights(self.store, self.open_source, run_range.months)

    def airports(self, run_range: RunRange) -> RunReport:
        prior = self.store.manifest.get(Partition(dataset=Dataset.AIRPORTS))
        record = collect_airports(self.store, self.downloader, self.open_source)
        if prior is not None and prior.generation == record.generation:
            return RunReport(already_complete=(Source.AIRPORTS.label,))
        return RunReport(collected=(Source.AIRPORTS.label,))

    def weather(self, run_range: RunRange) -> RunReport:
        return collect_missing_weather(
            self.store,
            self.downloader,
            self.open_source,
            run_range.weather_years,
            run_range.skipped_years,
            current_year=run_range.current_year,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = LoggingParser(
        description="Collect every missing flight, airport and weather partition"
    )
    add_command_arguments(parser)
    add_debug_argument(parser)
    return parser


def add_command_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", type=Source, choices=list(Source))
    parser.add_argument("--root", type=Path, default=StorageOptions().root)
    add_shared_root_argument(parser)
    parser.add_argument("--from", dest="start", metavar="YYYY-MM")
    parser.add_argument("--until", dest="end", metavar="YYYY-MM")
    parser.add_argument(
        "--first-copy",
        action="store_true",
        help="save the local store as the first stored state",
    )


def add_shared_root_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--shared-root",
        type=Path,
        metavar="PATH",
        help="read the shared On-Time files from this folder, not the volume",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = vars(parser.parse_args(argv))
    configure_from(arguments)
    command = CommandOptions(**arguments)
    try:
        return run_logged(partial(run_ingestion, command), "ingest")
    except RunRangeError as error:
        parser.error(str(error))


def collect_sources(
    store: Store, run_range: RunRange, command: CommandOptions
) -> RunReport:
    with requests.Session() as session:
        downloader = HttpDownloader(session=session, options=NetworkOptions())
        collection = Collection(
            store=store,
            downloader=downloader,
            open_source=cache(partial(open_shared_source, command.shared_root)),
        )
        skipped = (Source.FLIGHTS,) if is_upload_enabled(os.environ) else ()
        options = CollectionOptions(
            run_range=run_range, sources=command.sources, skipped=skipped
        )
        return collection.run(options)


def run_ingestion(command: CommandOptions) -> int:
    run_range = create_run_range(command.start, command.end, date.today())
    with open_workspace(command, os.environ) as root:
        return ingest_into(command, run_range, root)


@contextmanager
def open_workspace(
    command: CommandOptions, environ: Mapping[str, str]
) -> Generator[Path]:
    if command.first_copy or not is_upload_enabled(environ):
        yield command.root
        return
    with TemporaryDirectory(prefix="flightdelay-") as folder:
        logger.info("Using a temporary folder; it is deleted when the run ends")
        yield Path(folder)


def ingest_into(command: CommandOptions, run_range: RunRange, root: Path) -> int:
    store = create_store(StorageOptions(root=root))
    restoration = open_state(store, os.environ, first_copy=command.first_copy)
    store = replace(store, remote=restoration.remote)
    report = (
        RunReport()
        if restoration.stopped
        else collect_sources(store, run_range, command)
    )
    delivery = deliver_store(
        store, os.environ, restoration, collection_failed=report.has_failures
    )
    summary = report.as_dict | delivery.as_dict
    logger.info("%s", json.dumps(summary, indent=2), extra={"report": summary})
    failed = report.has_failures or delivery.has_failures
    return ExitCode.FAILURE if failed else ExitCode.SUCCESS


if __name__ == "__main__":
    raise SystemExit(main())

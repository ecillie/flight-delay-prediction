import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from pathlib import Path

import requests

from flightdelay.ingestion.airports.services import (
    airport_coordinates,
    collect_airports,
)
from flightdelay.ingestion.common.domain import (
    Downloader,
    HttpDownloader,
    NetworkOptions,
)
from flightdelay.ingestion.common.run import RunRangeError
from flightdelay.ingestion.on_time.services import collect_flights
from flightdelay.ingestion.on_time.shared import open_shared_source
from flightdelay.ingestion.run_all import (
    CommandOptions,
    ExitCode,
    add_command_arguments,
    add_shared_root_argument,
    run_ingestion,
)
from flightdelay.ingestion.weather.services import collect_weather
from flightdelay.log import (
    LoggingParser,
    add_debug_argument,
    configure_from,
    run_logged,
)
from flightdelay.storage.analytics import audit_store, compact_weather
from flightdelay.storage.domain import Dataset, Partition, StorageOptions
from flightdelay.storage.policy import find_partition_violation
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store, create_store

logger = logging.getLogger("flightdelay.cli")


class Command(StrEnum):
    FLIGHTS = "collect-flights"
    AIRPORTS = "collect-airports"
    WEATHER = "collect-weather"
    COMPACT = "compact-weather"
    AUDIT = "audit"
    INGEST = "ingest"


@dataclass(slots=True, kw_only=True, frozen=True)
class RunOptions:
    command: Command
    root: Path = Path("data")
    year: int | None = None
    month: int | None = None
    airport: str | None = None
    force: bool = False
    shared_root: Path | None = None


def record_summary(record: PartitionRecord) -> dict[str, object]:
    return {
        "dataset": record.dataset,
        "partition": record.partition_key,
        "generation": record.generation,
        "rows": record.rows,
        "status": record.status,
    }


@dataclass(slots=True, kw_only=True, frozen=True)
class Pipeline:
    store: Store
    downloader: Downloader

    def flights(self, options: RunOptions) -> dict[str, object]:
        partition = Partition(
            dataset=Dataset.FLIGHTS, year=options.year, month=options.month
        )
        open_source = partial(open_shared_source, options.shared_root)
        return record_summary(
            collect_flights(self.store, open_source, partition, force=options.force)
        )

    def airports(self, options: RunOptions) -> dict[str, object]:
        open_source = partial(open_shared_source, options.shared_root)
        return record_summary(
            collect_airports(
                self.store, self.downloader, open_source, force=options.force
            )
        )

    def weather(self, options: RunOptions) -> dict[str, object]:
        records = [
            collect_weather(
                self.store,
                self.downloader,
                Partition(dataset=Dataset.WEATHER, year=options.year, airport=airport),
                latitude,
                longitude,
                force=options.force,
            )
            for airport, latitude, longitude in airport_coordinates(
                self.store, options.airport
            )
        ]
        return {
            "complete_partitions": len(records),
            "rows": sum(record.rows for record in records),
        }

    def compact(self, options: RunOptions) -> dict[str, object]:
        assert options.year is not None
        return record_summary(
            compact_weather(self.store, options.year, force=options.force)
        )

    def audit(self, options: RunOptions) -> dict[str, object]:
        return audit_store(self.store)


def find_option_violation(options: RunOptions) -> ValueError | None:
    if options.command == Command.FLIGHTS:
        return find_partition_violation(
            Partition(
                dataset=Dataset.FLIGHTS,
                year=options.year,
                month=options.month,
                airport=options.airport,
            )
        )
    if options.command in (Command.WEATHER, Command.COMPACT):
        if options.year is None:
            return ValueError("--year is required")
        if options.command == Command.COMPACT and options.airport is not None:
            return ValueError("compaction covers a year; --airport does not apply")
        dataset = Dataset.WEATHER_YEAR if options.airport is None else Dataset.WEATHER
        return find_partition_violation(
            Partition(
                dataset=dataset,
                year=options.year,
                month=options.month,
                airport=options.airport,
            )
        )
    if any(
        value is not None for value in (options.year, options.month, options.airport)
    ):
        return ValueError("year, month and airport do not apply to this command")
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = LoggingParser(
        description="Collect and validate partitioned Parquet datasets"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    parsers = {command: commands.add_parser(command) for command in Command}
    add_command_arguments(parsers[Command.INGEST])
    for command in (
        Command.FLIGHTS,
        Command.AIRPORTS,
        Command.WEATHER,
        Command.COMPACT,
        Command.AUDIT,
    ):
        parsers[command].add_argument(
            "--root", type=Path, default=StorageOptions().root
        )
    for command in (Command.FLIGHTS, Command.WEATHER, Command.COMPACT):
        parsers[command].add_argument("--year", type=int)
    parsers[Command.FLIGHTS].add_argument("--month", type=int)
    for command in (Command.FLIGHTS, Command.AIRPORTS):
        add_shared_root_argument(parsers[command])
    parsers[Command.WEATHER].add_argument("--airport")
    for command in (
        Command.FLIGHTS,
        Command.AIRPORTS,
        Command.WEATHER,
        Command.COMPACT,
    ):
        parsers[command].add_argument("--force", action="store_true")
    for command_parser in parsers.values():
        add_debug_argument(command_parser)
    return parser


def run_command(options: RunOptions) -> int:
    store = create_store(StorageOptions(root=options.root))
    with requests.Session() as session:
        pipeline = Pipeline(
            store=store,
            downloader=HttpDownloader(session=session, options=NetworkOptions()),
        )
        handlers = {
            Command.FLIGHTS: pipeline.flights,
            Command.AIRPORTS: pipeline.airports,
            Command.WEATHER: pipeline.weather,
            Command.COMPACT: pipeline.compact,
            Command.AUDIT: pipeline.audit,
        }
        summary = handlers[options.command](options)
    logger.info("%s", json.dumps(summary, indent=2), extra={"report": summary})
    return ExitCode.SUCCESS


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = vars(parser.parse_args(argv))
    configure_from(arguments)
    command = Command(arguments.pop("command"))
    if command == Command.INGEST:
        try:
            ingestion = partial(run_ingestion, CommandOptions(**arguments))
            return run_logged(ingestion, command.value)
        except RunRangeError as error:
            parser.error(str(error))
    options = RunOptions(command=command, **arguments)
    if error := find_option_violation(options):
        parser.error(str(error))
    return run_logged(partial(run_command, options), command.value)


if __name__ == "__main__":
    raise SystemExit(main())

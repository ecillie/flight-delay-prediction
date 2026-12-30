"""Download a gold table into one Parquet file, only when run by hand."""

import argparse
import logging
import os
import re
import shutil
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol, runtime_checkable

import pyarrow.parquet as pq
import requests
from databricks.sdk.errors import DatabricksError, NotFound
from databricks.sdk.service.files import DirectoryEntry
from databricks.sdk.service.sql import (
    ExecuteStatementRequestOnWaitTimeout,
    StatementResponse,
    StatementState,
)

from flightdelay.databricks.errors import LoginFailedError
from flightdelay.databricks.settings import create_client, is_upload_enabled
from flightdelay.log import (
    LoggingParser,
    add_debug_argument,
    configure_from,
    run_logged,
)

logger = logging.getLogger("flightdelay.databricks.export")

PENDING = (StatementState.PENDING, StatementState.RUNNING)
VERSION_KEY = b"flightdelay.export"


@runtime_checkable
class Statements(Protocol):
    def execute_statement(
        self,
        statement: str,
        warehouse_id: str,
        *,
        on_wait_timeout: ExecuteStatementRequestOnWaitTimeout | None = None,
        wait_timeout: str | None = None,
    ) -> StatementResponse: ...

    def get_statement(self, statement_id: str) -> StatementResponse: ...


@runtime_checkable
class ExportFiles(Protocol):
    def list_directory_contents(
        self, directory_path: str
    ) -> Iterable[DirectoryEntry]: ...

    def download_to(self, file_path: str, destination: str) -> object: ...

    def delete(self, file_path: str) -> None: ...

    def delete_directory(self, directory_path: str) -> None: ...


@dataclass(slots=True, kw_only=True, frozen=True)
class ExportOptions:
    warehouse_id: str | None = None
    table: str = "workspace.gold.flight_features"
    folder: Path = Path("data/gold")
    volume: str = "workspace.gold.exports"
    poll_seconds: float = 5.0
    workers: int = 4

    @property
    def name(self) -> str:
        return self.table.rpartition(".")[2]

    @property
    def target(self) -> Path:
        return self.folder.joinpath(f"{self.name}.parquet")

    @property
    def remote_folder(self) -> str:
        return f"/Volumes/{self.volume.replace('.', '/')}/{self.name}"


@dataclass(slots=True, kw_only=True, frozen=True)
class Warehouse:
    statements: Statements
    warehouse_id: str
    poll_seconds: float


@dataclass(slots=True, kw_only=True, frozen=True)
class RemoteFile:
    path: str
    size_bytes: int

    @property
    def name(self) -> str:
        return self.path.rpartition("/")[2]


class ExportError(Exception):
    pass


class TableNameError(ExportError):
    def __init__(self, *, table: str) -> None:
        super().__init__(f"table must be named catalog.schema.table, not {table!r}")
        self.table = table


class QueryFailedError(ExportError):
    def __init__(self, *, table: str, detail: str) -> None:
        super().__init__(f"query of {table} failed: {detail}")
        self.table = table
        self.detail = detail


class RowCountError(ExportError):
    def __init__(self, *, expected: int, written: int) -> None:
        super().__init__(f"expected {expected} rows but downloaded {written}")
        self.expected = expected
        self.written = written


class WarehouseChoiceError(ExportError):
    def __init__(self, *, found: tuple[str, ...]) -> None:
        listed = ", ".join(found) or "none"
        super().__init__(f"choose a SQL warehouse with --warehouse-id; found: {listed}")
        self.found = found


def find_table_violation(table: str) -> TableNameError | None:
    if re.fullmatch(r"\w+\.\w+\.\w+", table):
        return None
    return TableNameError(table=table)


def find_state(response: StatementResponse) -> StatementState | None:
    return None if response.status is None else response.status.state


def describe_query_failure(response: StatementResponse) -> str:
    status = response.status
    if status is not None and status.error is not None and status.error.message:
        return status.error.message
    return f"state {find_state(response)}"


def run_statement(warehouse: Warehouse, statement: str, table: str) -> list[list[str]]:
    response = warehouse.statements.execute_statement(
        statement,
        warehouse.warehouse_id,
        on_wait_timeout=ExecuteStatementRequestOnWaitTimeout.CONTINUE,
        wait_timeout="50s",
    )
    statement_id = response.statement_id
    while statement_id is not None and find_state(response) in PENDING:
        time.sleep(warehouse.poll_seconds)
        response = warehouse.statements.get_statement(statement_id)
    if find_state(response) != StatementState.SUCCEEDED:
        detail = describe_query_failure(response)
        raise QueryFailedError(table=table, detail=detail)
    if response.result is None:
        return []
    return response.result.data_array or []


def find_version(warehouse: Warehouse, table: str) -> tuple[int, str]:
    statement = f"DESCRIBE HISTORY {table} LIMIT 1"
    version, timestamp = run_statement(warehouse, statement, table)[0][:2]
    return int(version), f"v{version}-{re.sub(r'[^0-9]', '', timestamp)}"


def list_entries(files: ExportFiles, path: str) -> tuple[DirectoryEntry, ...]:
    try:
        return tuple(files.list_directory_contents(path))
    except NotFound:
        return ()


def delete_tree(files: ExportFiles, path: str) -> None:
    for entry in list_entries(files, path):
        child = (entry.path or "").rstrip("/")
        if entry.is_directory:
            delete_tree(files, child)
            continue
        files.delete(child)
    files.delete_directory(path)


def write_export(
    warehouse: Warehouse,
    files: ExportFiles,
    options: ExportOptions,
    version: int,
    label: str,
) -> tuple[int, tuple[RemoteFile, ...]]:
    table = options.table
    source = f"{table} VERSION AS OF {version}"
    count = run_statement(warehouse, f"SELECT COUNT(*) FROM {source}", table)
    remote = f"{options.remote_folder}/{label}"
    entries = list_entries(files, remote)
    if not any((entry.path or "").endswith("/_SUCCESS") for entry in entries):
        logger.info("writing %s to %s", table, remote)
        run_statement(warehouse, f"CREATE VOLUME IF NOT EXISTS {options.volume}", table)
        run_statement(
            warehouse,
            f"INSERT OVERWRITE DIRECTORY '{remote}' USING PARQUET "
            f"OPTIONS (compression 'zstd') SELECT * FROM {source}",
            table,
        )
        entries = list_entries(files, remote)
    parts = tuple(
        RemoteFile(path=entry.path or "", size_bytes=entry.file_size or 0)
        for entry in entries
        if (entry.path or "").endswith(".parquet")
    )
    return int(count[0][0]), parts


def is_downloaded(file: RemoteFile, folder: Path) -> bool:
    path = folder.joinpath(file.name)
    return path.is_file() and path.stat().st_size == file.size_bytes


def download_file(files: ExportFiles, file: RemoteFile, staging: Path) -> None:
    partial_path = staging.joinpath(f"{file.name}.partial")
    files.download_to(file.path, str(partial_path))
    os.replace(partial_path, staging.joinpath(file.name))


def download_parts(
    files: ExportFiles,
    parts: tuple[RemoteFile, ...],
    staging: Path,
    workers: int,
) -> None:
    missing = tuple(file for file in parts if not is_downloaded(file, staging))
    logger.info(
        "downloading %d of %d files, %.1f MB",
        len(missing),
        len(parts),
        sum(file.size_bytes for file in missing) / 1_000_000,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_file, files, file, staging) for file in missing]
        for done, future in enumerate(as_completed(futures), start=1):
            future.result()
            logger.info("downloaded %d of %d files", done, len(missing))


def holds_version(path: Path, label: str) -> bool:
    if not path.is_file():
        return False
    metadata = pq.read_schema(path).metadata or {}
    return metadata.get(VERSION_KEY) == label.encode()


def merge_parts(parts: tuple[Path, ...], target: Path, label: str) -> None:
    schema = pq.read_schema(parts[0]).with_metadata({VERSION_KEY: label.encode()})
    with pq.ParquetWriter(target, schema, compression="zstd") as writer:
        for part in parts:
            with pq.ParquetFile(part) as source:
                for index in range(source.num_row_groups):
                    writer.write_table(source.read_row_group(index))


def export_table(
    statements: Statements,
    files: ExportFiles,
    warehouse_id: str,
    options: ExportOptions,
) -> int:
    if violation := find_table_violation(options.table):
        raise violation
    warehouse = Warehouse(
        statements=statements,
        warehouse_id=warehouse_id,
        poll_seconds=options.poll_seconds,
    )
    version, label = find_version(warehouse, options.table)
    if holds_version(options.target, label):
        logger.info("%s is already up to date", options.target)
        return pq.read_metadata(options.target).num_rows
    expected, parts = write_export(warehouse, files, options, version, label)
    staging = options.folder.joinpath(f".{options.name}-{label}")
    for stale in options.folder.glob(f".{options.name}-*"):
        if stale != staging:
            shutil.rmtree(stale)
    staging.mkdir(parents=True, exist_ok=True)
    download_parts(files, parts, staging, options.workers)
    downloaded = tuple(sorted(staging.joinpath(file.name) for file in parts))
    written = sum(pq.read_metadata(path).num_rows for path in downloaded)
    if written != expected or written == 0:
        shutil.rmtree(staging)
        raise RowCountError(expected=expected, written=written)
    logger.info("joining %d files into %s", len(downloaded), options.target)
    merged = staging.joinpath("merged.partial")
    merge_parts(downloaded, merged, label)
    os.replace(merged, options.target)
    shutil.rmtree(staging)
    for entry in list_entries(files, options.remote_folder):
        old = (entry.path or "").rstrip("/")
        if entry.is_directory and not old.endswith(f"/{label}"):
            delete_tree(files, old)
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = LoggingParser(
        description="Download a gold table into one compressed Parquet file"
    )
    defaults = ExportOptions()
    parser.add_argument("--table", default=defaults.table)
    parser.add_argument("--folder", type=Path, default=defaults.folder)
    parser.add_argument("--warehouse-id")
    add_debug_argument(parser)
    return parser


def choose_warehouse(found: tuple[str, ...]) -> str:
    if len(found) != 1:
        raise WarehouseChoiceError(found=found)
    return found[0]


def download_table(options: ExportOptions) -> int:
    try:
        client = create_client()
        warehouse_id = options.warehouse_id or choose_warehouse(
            tuple(item.id for item in client.warehouses.list() if item.id)
        )
        rows = export_table(
            client.statement_execution, client.files, warehouse_id, options
        )
    except (ExportError, LoginFailedError) as error:
        logger.error("%s", error)
        return 1
    except (DatabricksError, requests.RequestException) as error:
        logger.error("download failed: %s; run again to resume", type(error).__name__)
        logger.debug("download failed", exc_info=True)
        return 1
    logger.info(
        "%d rows in %s",
        rows,
        options.target,
        extra={"rows": rows, "path": options.target},
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = vars(parser.parse_args(argv))
    configure_from(arguments)
    options = ExportOptions(**arguments)
    if not is_upload_enabled(os.environ):
        parser.error("set DATABRICKS_HOST or DATABRICKS_CONFIG_PROFILE")
    return run_logged(partial(download_table, options), "export")


if __name__ == "__main__":
    raise SystemExit(main())

"""Download a gold table into one local Parquet file, only when run by hand."""

import argparse
import logging
import os
import re
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol, runtime_checkable

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from databricks.sdk.errors import DatabricksError
from databricks.sdk.service.sql import (
    Disposition,
    ExecuteStatementRequestOnWaitTimeout,
    Format,
    ResultData,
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


@runtime_checkable
class Statements(Protocol):
    def execute_statement(
        self,
        statement: str,
        warehouse_id: str,
        *,
        disposition: Disposition | None = None,
        format: Format | None = None,
        on_wait_timeout: ExecuteStatementRequestOnWaitTimeout | None = None,
        wait_timeout: str | None = None,
    ) -> StatementResponse: ...

    def get_statement(self, statement_id: str) -> StatementResponse: ...

    def get_statement_result_chunk_n(
        self, statement_id: str, chunk_index: int
    ) -> ResultData: ...


@runtime_checkable
class Fetch(Protocol):
    def __call__(self, url: str) -> bytes: ...


@dataclass(slots=True, kw_only=True, frozen=True)
class ExportOptions:
    warehouse_id: str | None = None
    table: str = "workspace.gold.flight_features"
    folder: Path = Path("data/gold")
    poll_seconds: float = 5.0

    @property
    def target(self) -> Path:
        return self.folder.joinpath(f"{self.table.rpartition('.')[2]}.parquet")


@dataclass(slots=True, kw_only=True, frozen=True)
class QueryResult:
    statement_id: str
    chunks: int
    rows: int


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


@dataclass(slots=True, kw_only=True, frozen=True)
class LinkFetch:
    timeout_seconds: float = 300.0

    def __call__(self, url: str) -> bytes:
        response = requests.get(url, timeout=self.timeout_seconds)
        response.raise_for_status()
        return response.content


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


def run_query(
    statements: Statements, warehouse_id: str, options: ExportOptions
) -> QueryResult:
    response = statements.execute_statement(
        f"SELECT * FROM {options.table}",
        warehouse_id,
        disposition=Disposition.EXTERNAL_LINKS,
        format=Format.ARROW_STREAM,
        on_wait_timeout=ExecuteStatementRequestOnWaitTimeout.CONTINUE,
        wait_timeout="50s",
    )
    statement_id = response.statement_id
    while statement_id is not None and find_state(response) in PENDING:
        time.sleep(options.poll_seconds)
        response = statements.get_statement(statement_id)
    manifest = response.manifest
    succeeded = find_state(response) == StatementState.SUCCEEDED
    if statement_id is None or manifest is None or not succeeded:
        detail = describe_query_failure(response)
        raise QueryFailedError(table=options.table, detail=detail)
    return QueryResult(
        statement_id=statement_id,
        chunks=manifest.total_chunk_count or 0,
        rows=manifest.total_row_count or 0,
    )


def read_tables(
    statements: Statements, fetch: Fetch, result: QueryResult
) -> Iterator[pa.Table]:
    for index in range(result.chunks):
        chunk = statements.get_statement_result_chunk_n(result.statement_id, index)
        links = (link.external_link for link in chunk.external_links or ())
        for url in filter(None, links):
            yield pa.ipc.open_stream(fetch(url)).read_all()
        logger.info("downloaded chunk %d of %d", index + 1, result.chunks)


def write_tables(tables: Iterator[pa.Table], path: Path) -> int:
    first = next(tables, None)
    if first is None:
        return 0
    rows = first.num_rows
    with pq.ParquetWriter(path, first.schema, compression="zstd") as writer:
        writer.write_table(first)
        for table in tables:
            writer.write_table(table)
            rows += table.num_rows
    return rows


def export_table(
    statements: Statements, fetch: Fetch, warehouse_id: str, options: ExportOptions
) -> int:
    if violation := find_table_violation(options.table):
        raise violation
    result = run_query(statements, warehouse_id, options)
    options.folder.mkdir(parents=True, exist_ok=True)
    partial = options.target.with_suffix(".partial")
    try:
        rows = write_tables(read_tables(statements, fetch, result), partial)
        if rows != result.rows or rows == 0:
            raise RowCountError(expected=result.rows, written=rows)
        os.replace(partial, options.target)
    finally:
        partial.unlink(missing_ok=True)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = LoggingParser(
        description="Download a gold table into a local Parquet file"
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
            client.statement_execution, LinkFetch(), warehouse_id, options
        )
    except (ExportError, LoginFailedError) as error:
        logger.error("%s", error)
        return 1
    except (DatabricksError, requests.RequestException) as error:
        logger.error("download failed: %s", type(error).__name__)
        logger.debug("download failed", exc_info=True)
        return 1
    logger.info(
        "%d rows written to %s",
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

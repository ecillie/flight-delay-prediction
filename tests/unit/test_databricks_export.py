"""Downloading a gold table into a local Parquet file."""

from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from databricks.sdk.service.sql import (
    ExternalLink,
    ResultData,
    ResultManifest,
    StatementResponse,
    StatementState,
    StatementStatus,
)

from flightdelay.databricks.export import (
    ExportOptions,
    QueryFailedError,
    RowCountError,
    TableNameError,
    export_table,
)


def encode_stream(values: list[int]) -> bytes:
    table = pa.table({"flight": values})
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()


@dataclass(slots=True, kw_only=True, frozen=True)
class FakeStatements:
    chunks: int = 2
    total_rows: int = 4
    state: StatementState = StatementState.SUCCEEDED

    def execute_statement(
        self, statement: str, warehouse_id: str, **settings: object
    ) -> StatementResponse:
        return StatementResponse(
            statement_id="one",
            status=StatementStatus(state=StatementState.PENDING),
        )

    def get_statement(self, statement_id: str) -> StatementResponse:
        return StatementResponse(
            statement_id=statement_id,
            status=StatementStatus(state=self.state),
            manifest=ResultManifest(
                total_chunk_count=self.chunks, total_row_count=self.total_rows
            ),
        )

    def get_statement_result_chunk_n(
        self, statement_id: str, chunk_index: int
    ) -> ResultData:
        return ResultData(external_links=[ExternalLink(external_link=f"{chunk_index}")])


def fetch_chunk(url: str) -> bytes:
    start = int(url) * 2
    return encode_stream([start, start + 1])


class TestExportTable:
    @pytest.fixture
    def options(self, tmp_path: Path) -> ExportOptions:
        return ExportOptions(folder=tmp_path, poll_seconds=0)

    def test_every_chunk_lands_in_one_file(self, options: ExportOptions) -> None:
        rows = export_table(FakeStatements(), fetch_chunk, "w", options)

        assert rows == 4
        assert pq.read_table(options.target)["flight"].to_pylist() == [0, 1, 2, 3]
        assert list(options.folder.iterdir()) == [options.target]

    @pytest.mark.parametrize(
        ("statements", "error"),
        [
            pytest.param(FakeStatements(total_rows=5), RowCountError, id="short"),
            pytest.param(FakeStatements(chunks=0, total_rows=0), RowCountError, id="0"),
            pytest.param(
                FakeStatements(state=StatementState.FAILED),
                QueryFailedError,
                id="query",
            ),
        ],
    )
    def test_a_failure_keeps_the_previous_file(
        self,
        options: ExportOptions,
        statements: FakeStatements,
        error: type[Exception],
    ) -> None:
        options.target.write_bytes(b"previous")

        with pytest.raises(error):
            export_table(statements, fetch_chunk, "w", options)

        assert options.target.read_bytes() == b"previous"
        assert list(options.folder.iterdir()) == [options.target]

    def test_a_table_name_cannot_carry_sql(self, tmp_path: Path) -> None:
        options = ExportOptions(table="a.b.c; DROP", folder=tmp_path)

        with pytest.raises(TableNameError):
            export_table(FakeStatements(), fetch_chunk, "w", options)

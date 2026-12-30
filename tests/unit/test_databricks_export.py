"""Downloading a gold table as Parquet files from an export volume."""

import re
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from databricks.sdk.errors import NotFound
from databricks.sdk.service.files import DirectoryEntry
from databricks.sdk.service.sql import (
    ResultData,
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


def encode_part(values: list[int]) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(pa.table({"flight": values}), sink)
    return sink.getvalue().to_pybytes()


@dataclass(slots=True, kw_only=True)
class FakeFiles:
    contents: dict[str, bytes] = field(default_factory=dict)
    downloads: list[str] = field(default_factory=list)
    refused: set[str] = field(default_factory=set)

    def list_directory_contents(self, directory_path: str) -> list[DirectoryEntry]:
        prefix = f"{directory_path}/"
        inside = [path for path in self.contents if path.startswith(prefix)]
        if not inside:
            raise NotFound("no directory")
        children = sorted({path.removeprefix(prefix).split("/")[0] for path in inside})
        return [
            DirectoryEntry(
                path=f"{prefix}{child}",
                is_directory=f"{prefix}{child}" not in self.contents,
                file_size=len(self.contents.get(f"{prefix}{child}", b"")),
            )
            for child in children
        ]

    def download_to(self, file_path: str, destination: str) -> None:
        if file_path.rpartition("/")[2] in self.refused:
            raise NotFound("gone")
        self.downloads.append(file_path)
        Path(destination).write_bytes(self.contents[file_path])

    def delete(self, file_path: str) -> None:
        del self.contents[file_path]

    def delete_directory(self, directory_path: str) -> None:
        return None


@dataclass(slots=True, kw_only=True)
class FakeStatements:
    files: FakeFiles
    version: int = 3
    rows: int = 4
    state: StatementState = StatementState.SUCCEEDED
    writes: int = 0

    def execute_statement(
        self, statement: str, warehouse_id: str, **settings: object
    ) -> StatementResponse:
        data: list[list[str]] = []
        if statement.startswith("DESCRIBE HISTORY"):
            data = [[str(self.version), "2026-12-26T00:00:00Z"]]
        if statement.startswith("SELECT COUNT"):
            data = [[str(self.rows)]]
        if found := re.match(r"INSERT OVERWRITE DIRECTORY '([^']+)'", statement):
            self.writes += 1
            folder = found[1]
            self.files.contents |= {
                f"{folder}/_SUCCESS": b"",
                f"{folder}/part-0-{self.version}.parquet": encode_part([0, 1]),
                f"{folder}/part-1-{self.version}.parquet": encode_part([2, 3]),
            }
        return StatementResponse(
            statement_id="one",
            status=StatementStatus(state=self.state),
            result=ResultData(data_array=data),
        )

    def get_statement(self, statement_id: str) -> StatementResponse:
        return StatementResponse(statement_id=statement_id)


@pytest.fixture
def options(tmp_path: Path) -> ExportOptions:
    return ExportOptions(folder=tmp_path, poll_seconds=0, workers=1)


@pytest.fixture
def files() -> FakeFiles:
    return FakeFiles()


@pytest.fixture
def statements(files: FakeFiles) -> FakeStatements:
    return FakeStatements(files=files)


class TestExportTable:
    def run(self, statements: FakeStatements, options: ExportOptions) -> list[int]:
        export_table(statements, statements.files, "w", options)
        table = pq.read_table(options.target)
        return sorted(table["flight"].to_pylist())

    def test_every_part_lands_in_the_table_folder(
        self, statements: FakeStatements, options: ExportOptions
    ) -> None:
        assert self.run(statements, options) == [0, 1, 2, 3]
        assert list(options.folder.iterdir()) == [options.target]
        assert options.target.name == "flight_features.parquet"

    def test_unchanged_table_is_neither_written_nor_downloaded_again(
        self, statements: FakeStatements, options: ExportOptions
    ) -> None:
        self.run(statements, options)
        statements.files.downloads.clear()

        self.run(statements, options)

        assert statements.writes == 1
        assert statements.files.downloads == []

    def test_new_version_replaces_the_file_and_the_volume_export(
        self, statements: FakeStatements, options: ExportOptions
    ) -> None:
        self.run(statements, options)
        statements.version = 4

        self.run(statements, options)

        assert statements.writes == 2
        assert list(options.folder.iterdir()) == [options.target]
        assert all("/v4-" in path for path in statements.files.contents)

    def test_interrupted_download_resumes(
        self, statements: FakeStatements, options: ExportOptions
    ) -> None:
        statements.files.refused.add("part-1-3.parquet")
        with pytest.raises(NotFound):
            self.run(statements, options)
        statements.files.refused.clear()
        statements.files.downloads.clear()

        assert self.run(statements, options) == [0, 1, 2, 3]
        assert [path[-16:] for path in statements.files.downloads] == [
            "part-1-3.parquet"
        ]

    def test_short_export_keeps_the_previous_file(
        self, statements: FakeStatements, options: ExportOptions
    ) -> None:
        self.run(statements, options)
        previous = options.target.read_bytes()
        statements.version, statements.rows = 4, 5

        with pytest.raises(RowCountError):
            self.run(statements, options)

        assert options.target.read_bytes() == previous
        assert list(options.folder.iterdir()) == [options.target]

    def test_failed_query_is_reported(
        self, statements: FakeStatements, options: ExportOptions
    ) -> None:
        statements.state = StatementState.FAILED

        with pytest.raises(QueryFailedError):
            self.run(statements, options)

    def test_a_table_name_cannot_carry_sql(
        self, statements: FakeStatements, tmp_path: Path
    ) -> None:
        options = ExportOptions(table="a.b.c; DROP", folder=tmp_path)

        with pytest.raises(TableNameError):
            self.run(statements, options)

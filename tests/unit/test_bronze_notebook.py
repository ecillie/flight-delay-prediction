import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from flightdelay.ingestion.on_time.carriers import CarrierOptions

NOTEBOOK = (
    Path(__file__)
    .parents[2]
    .joinpath("Databricks", "notebooks", "01_bronze_raw_data_ingestion.ipynb")
)


def load_cell(marker: str, namespace: dict[str, object]) -> None:
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    sources = ("".join(cell["source"]) for cell in cells)
    exec(next(source for source in sources if marker in source), namespace)


@dataclass(slots=True, kw_only=True, frozen=True)
class FakeFrame:
    columns: list[str]


@dataclass(slots=True, kw_only=True, frozen=True)
class FakeSpark:
    columns_by_month: dict[str, list[str]] = field(default_factory=dict)
    statements: list[str] = field(default_factory=list)

    @property
    def read(self) -> FakeSpark:
        return self

    def parquet(self, path: str) -> FakeFrame:
        month = Path(path).parent.name
        columns = self.columns_by_month.get(month, ["Operating_Airline", "Origin"])
        return FakeFrame(columns=columns)

    def sql(self, statement: str) -> None:
        self.statements.append(statement)


@pytest.fixture
def definitions() -> dict[str, object]:
    namespace: dict[str, object] = {}
    load_cell("REPORTING_BY_YEAR = {", namespace)
    return namespace


class TestBronzeNotebookCarriers:
    def test_lists_the_same_reporting_airlines(
        self, definitions: dict[str, object]
    ) -> None:
        assert definitions["REPORTING_BY_YEAR"] == CarrierOptions().reporting_by_year

    def test_fills_the_same_columns(self, definitions: dict[str, object]) -> None:
        assert definitions["FILLED_COLUMNS"] == CarrierOptions().filled_columns


class TestBronzeFlightsView:
    @pytest.fixture
    def shared(self, tmp_path: Path) -> Path:
        return tmp_path.joinpath("on_time")

    @pytest.fixture
    def spark(self) -> FakeSpark:
        return FakeSpark()

    @pytest.fixture
    def notebook(
        self, definitions: dict[str, object], shared: Path, spark: FakeSpark
    ) -> dict[str, object]:
        definitions.update(
            CATALOG="workspace",
            BRONZE_SCHEMA="bronze",
            SHARED_PATH=str(shared),
            FIRST_YEAR=2023,
            spark=spark,
        )
        load_cell("def ingest_to_bronze", definitions)
        return definitions

    def publish(self, shared: Path, *months: tuple[int, int]) -> None:
        for year, month in months:
            folder = shared.joinpath(f"year={year}", f"month={month:02d}")
            folder.mkdir(parents=True)
            folder.joinpath("record.json").touch()

    def refresh(self, notebook: dict[str, object]) -> None:
        ingest = notebook["ingest_to_bronze"]
        assert callable(ingest)
        ingest("flights")

    def test_selects_each_published_month_from_2023(
        self, notebook: dict[str, object], shared: Path, spark: FakeSpark
    ) -> None:
        self.publish(shared, (2022, 12), (2023, 1), (2025, 2))

        self.refresh(notebook)

        [statement] = spark.statements
        head = "CREATE OR REPLACE VIEW workspace.bronze.flights AS\n"
        selects = statement.removeprefix(head).split("\nUNION ALL\n")
        assert statement.startswith(head)
        assert [select.rsplit("on_time/", 1)[1] for select in selects] == [
            "year=2023/month=01/data.parquet`",
            "year=2025/month=02/data.parquet`",
        ]

    def test_picks_up_a_new_month_on_the_next_run(
        self, notebook: dict[str, object], shared: Path, spark: FakeSpark
    ) -> None:
        self.publish(shared, (2023, 1))
        self.refresh(notebook)
        self.publish(shared, (2023, 2))

        self.refresh(notebook)

        assert [text.count("FROM parquet.") for text in spark.statements] == [1, 2]

    @pytest.mark.parametrize(
        ("months", "error"),
        [
            pytest.param([], FileNotFoundError, id="missing-folder"),
            pytest.param([(2022, 12)], FileNotFoundError, id="no-month-from-2023"),
            pytest.param([(2023, 1), (2099, 1)], ValueError, id="unlisted-year"),
        ],
    )
    def test_fails_before_changing_the_view(
        self,
        notebook: dict[str, object],
        shared: Path,
        spark: FakeSpark,
        months: list[tuple[int, int]],
        error: type[Exception],
    ) -> None:
        self.publish(shared, *months)

        with pytest.raises(error):
            self.refresh(notebook)

        assert spark.statements == []

    def test_refuses_a_month_with_other_columns(
        self, notebook: dict[str, object], shared: Path, spark: FakeSpark
    ) -> None:
        self.publish(shared, (2023, 1), (2023, 2))
        spark.columns_by_month["month=02"] = ["Operating_Airline", "Dest"]

        with pytest.raises(ValueError, match="month=02"):
            self.refresh(notebook)

        assert spark.statements == []

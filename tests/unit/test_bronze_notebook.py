import json
from pathlib import Path

import pytest

from flightdelay.ingestion.on_time.carriers import CarrierOptions

NOTEBOOK = (
    Path(__file__)
    .parents[2]
    .joinpath("Databricks", "notebooks", "01_bronze_raw_data_ingestion.ipynb")
)


class TestBronzeNotebookCarriers:
    @pytest.fixture
    def definitions(self) -> dict[str, object]:
        cells = json.loads(NOTEBOOK.read_text())["cells"]
        source = next(
            text
            for text in ("".join(cell["source"]) for cell in cells)
            if "REPORTING_BY_YEAR = {" in text
        )
        namespace: dict[str, object] = {}
        exec(source, namespace)
        return namespace

    def test_lists_the_same_reporting_airlines(
        self, definitions: dict[str, object]
    ) -> None:
        assert definitions["REPORTING_BY_YEAR"] == CarrierOptions().reporting_by_year

    def test_fills_the_same_columns(self, definitions: dict[str, object]) -> None:
        assert definitions["FILLED_COLUMNS"] == CarrierOptions().filled_columns

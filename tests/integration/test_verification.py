from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from flightdelay.storage.schemas import flight_source_schema
from flightdelay.verification import VerificationOptions, verify_pipeline_timings


@pytest.fixture
def options(tmp_path: Path, flight_frame: pd.DataFrame) -> VerificationOptions:
    frame = flight_frame.assign(
        Reporting_Airline=["9E", "OH", "OO"],
        Flight_Number_Reporting_Airline=[11, 22, 33],
    )
    table = pa.Table.from_pandas(
        frame, schema=flight_source_schema(), preserve_index=False
    )
    pq.write_table(table, tmp_path.joinpath("raw_ontime_flights.parquet"))
    return VerificationOptions(pilot=tmp_path, repeats=1)


def test_shared_load_matches_the_sqlite_baseline(
    options: VerificationOptions, tmp_path: Path
) -> None:
    result = verify_pipeline_timings(options, tmp_path.joinpath("scratch"))
    assert result["rows"] == 3
    assert result["model_inputs_equal"] is True

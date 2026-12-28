from collections.abc import Generator, Iterable

import pandas as pd
import pyarrow as pa

from flightdelay.ingestion.on_time.carriers import CarrierOptions
from flightdelay.storage.domain import BatchPair, Dataset, Partition
from flightdelay.storage.errors import DataValidationError
from flightdelay.storage.policy import scheduled_hours
from flightdelay.storage.schemas import flight_source_schema, get_schemas


def fill_reporting_columns(
    frame: pd.DataFrame, year: int, carriers: CarrierOptions
) -> pd.DataFrame:
    listed = frame["Operating_Airline"].isin(carriers.reporting_by_year[year])
    filled = {
        target: frame[source].where(listed)
        for target, source in carriers.filled_columns
    }
    return frame.assign(**filled)


def find_frame_schema(frame: pd.DataFrame) -> pa.Schema:
    if "Marketing_Airline_Network" not in frame:
        return flight_source_schema()
    marketing = flight_source_schema(marketing=True)
    if "Reporting_Airline" not in frame:
        return marketing
    return pa.unify_schemas([flight_source_schema(), marketing])


def prepare_flight_pair(
    frame: pd.DataFrame,
    partition: Partition,
    first_record: int,
    legacy_ids: pa.Array | None = None,
) -> BatchPair:
    schema = find_frame_schema(frame)
    if set(frame.columns) != set(schema.names):
        raise DataValidationError(
            dataset="flights", reason="source columns differ from schema"
        )
    raw = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    count = len(frame)
    numbers = list(range(first_record, first_record + count))
    identifiers = legacy_ids if legacy_ids is not None else pa.nulls(count, pa.int64())
    additions = (
        ("source_year", pa.array([partition.year] * count, pa.int64())),
        ("source_month", pa.array([partition.month] * count, pa.int64())),
        ("source_rowid", identifiers),
        ("source_record_number", pa.array(numbers, pa.int64())),
        (
            "record_id",
            pa.array(
                [
                    f"bts:{partition.year}:{partition.month:02d}:{number}"
                    for number in numbers
                ]
            ),
        ),
    )
    for name, array in additions:
        raw = raw.append_column(name, array)
    schemas = get_schemas(Dataset.FLIGHTS)
    for field in schemas.raw:
        if field.name not in raw.column_names:
            raw = raw.append_column(field, pa.nulls(count, field.type))
    raw = raw.select(schemas.raw.names).cast(schemas.raw)
    cleaned = raw.append_column(
        "CRSDepHour", pa.array(scheduled_hours(frame["CRSDepTime"]), pa.int64())
    )
    cleaned = cleaned.append_column(
        "CRSArrHour", pa.array(scheduled_hours(frame["CRSArrTime"]), pa.int64())
    )
    return BatchPair(raw=raw, cleaned=cleaned.cast(schemas.cleaned))


def prepare_flight_batches(
    frames: Iterable[pd.DataFrame], partition: Partition
) -> Generator[BatchPair]:
    first_record = 1
    for frame in frames:
        yield prepare_flight_pair(frame, partition, first_record)
        first_record += len(frame)

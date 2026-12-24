import zipfile
from collections.abc import Generator, Iterable
from dataclasses import dataclass
from io import BytesIO

import pandas as pd
import pyarrow as pa

from flightdelay.storage.domain import BatchPair, Dataset, Partition
from flightdelay.storage.errors import DataValidationError
from flightdelay.storage.policy import scheduled_hours
from flightdelay.storage.schemas import flight_source_schema, get_schemas


def flight_csv_frames(payload: bytes, batch_rows: int) -> Generator[pd.DataFrame]:
    schema = pa.unify_schemas(
        [flight_source_schema(), flight_source_schema(marketing=True)]
    )
    dtypes = {"int64": "Int64", "double": "Float64", "string": "string"}
    columns = {field.name: dtypes[str(field.type)] for field in schema}
    columns["Operating_Airline "] = "string"
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        csv_files = [
            name for name in archive.namelist() if name.lower().endswith(".csv")
        ]
        if len(csv_files) != 1:
            raise DataValidationError(
                dataset="flights", reason="expected exactly one CSV in ZIP"
            )
        with archive.open(csv_files[0]) as handle:
            for frame in pd.read_csv(handle, chunksize=batch_rows, dtype=columns):
                frame = frame.rename(columns=str.strip)
                source = flight_source_schema(
                    marketing="Marketing_Airline_Network" in frame
                )
                trailing = f"Unnamed: {len(source)}"
                if trailing in frame.columns:
                    if frame[trailing].notna().any():
                        raise DataValidationError(
                            dataset="flights", reason="unexpected trailing column data"
                        )
                    frame = frame.drop(columns=[trailing])
                yield frame


@dataclass(slots=True, kw_only=True, frozen=True)
class JoinOptions:
    max_unmatched_share: float = 0.01
    reporting_keys: tuple[str, ...] = (
        "FlightDate",
        "Origin",
        "Dest",
        "CRSDepTime",
        "Reporting_Airline",
        "Flight_Number_Reporting_Airline",
    )
    marketing_keys: tuple[str, ...] = (
        "FlightDate",
        "Origin",
        "Dest",
        "CRSDepTime",
        "Operating_Airline",
        "Flight_Number_Operating_Airline",
    )


@dataclass(slots=True, kw_only=True)
class MarketingJoin:
    lookup: pd.DataFrame
    options: JoinOptions
    unmatched_rows: int = 0
    total_rows: int = 0

    def join_frames(self, frames: Iterable[pd.DataFrame]) -> Generator[pd.DataFrame]:
        self.unmatched_rows = 0
        self.total_rows = 0
        for frame in frames:
            yield self.join_frame(frame)
        if self.unmatched_rows > self.total_rows * self.options.max_unmatched_share:
            raise DataValidationError(
                dataset="flights",
                reason=(
                    f"{self.unmatched_rows} of {self.total_rows} rows "
                    "have no marketing match, above the limit of "
                    f"{self.options.max_unmatched_share:.2%}"
                ),
            )

    def join_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        names = list(self.options.reporting_keys)
        if not set(names) <= set(frame.columns):
            raise DataValidationError(
                dataset="flights", reason="reporting file lacks match columns"
            )
        keys = pd.MultiIndex.from_frame(frame[names])
        self.unmatched_rows += int((~keys.isin(self.lookup.index)).sum())
        self.total_rows += len(frame)
        copied = self.lookup.reindex(keys).set_axis(frame.index)
        return pd.concat([frame, copied], axis=1)


def read_marketing_join(
    frames: Iterable[pd.DataFrame], *, options: JoinOptions | None = None
) -> MarketingJoin:
    settings = options if options is not None else JoinOptions()
    reporting = set(flight_source_schema().names)
    copied = [
        name
        for name in flight_source_schema(marketing=True).names
        if name not in reporting
    ]
    keys = list(settings.marketing_keys)
    held = list(dict.fromkeys([*keys, *copied]))
    parts = []
    for frame in frames:
        if not set(held) <= set(frame.columns):
            raise DataValidationError(
                dataset="flights", reason="marketing file lacks required columns"
            )
        parts.append(frame[held])
    if not parts:
        raise DataValidationError(dataset="flights", reason="marketing file is empty")
    month = pd.concat(parts, ignore_index=True)
    lookup = month[copied].set_axis(pd.MultiIndex.from_frame(month[keys]))
    if not lookup.index.is_unique:
        raise DataValidationError(
            dataset="flights", reason="marketing file has a duplicated match key"
        )
    return MarketingJoin(lookup=lookup, options=settings)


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

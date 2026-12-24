from collections.abc import Generator
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from flightdelay.ingestion.common.transforms import frame_pairs
from flightdelay.ingestion.weather.schemas import WeatherResponse
from flightdelay.storage.domain import BatchPair, Dataset, Partition
from flightdelay.storage.errors import DataValidationError
from flightdelay.storage.schemas import get_schemas


def prepare_weather_batches(
    payload: WeatherResponse,
    partition: Partition,
    latitude: float,
    longitude: float,
    batch_rows: int,
) -> Generator[BatchPair]:
    values = payload.hourly.model_dump(exclude={"time"})
    if any(len(column) != len(payload.hourly.time) for column in values.values()):
        raise DataValidationError(
            dataset="weather", reason="hourly arrays have unequal lengths"
        )
    times = pd.to_datetime(pd.Series(payload.hourly.time))
    if times.dt.tz is not None:
        raise DataValidationError(
            dataset="weather",
            reason="expected local timestamps without timezone conversion",
        )
    frame = pd.DataFrame(values)
    frame["airport_code"] = partition.airport
    frame["latitude"] = latitude
    frame["longitude"] = longitude
    frame["weather_datetime"] = times.dt.strftime("%Y-%m-%d %H:%M:%S")
    schemas = get_schemas(Dataset.WEATHER)
    raw = pa.Table.from_pandas(frame, schema=schemas.raw, preserve_index=False)
    frame["weather_date"] = times.dt.strftime("%Y-%m-%d")
    frame["weather_hour"] = times.dt.hour
    cleaned = pa.Table.from_pandas(frame, schema=schemas.cleaned, preserve_index=False)
    yield from frame_pairs(raw, cleaned, batch_rows)


def read_stored_batches(
    raw_path: Path, cleaned_path: Path, batch_rows: int
) -> Generator[BatchPair]:
    with pq.ParquetFile(raw_path) as raw, pq.ParquetFile(cleaned_path) as cleaned:
        batches = zip(
            raw.iter_batches(batch_size=batch_rows),
            cleaned.iter_batches(batch_size=batch_rows),
            strict=True,
        )
        for raw_batch, cleaned_batch in batches:
            yield BatchPair(
                raw=pa.Table.from_batches([raw_batch]),
                cleaned=pa.Table.from_batches([cleaned_batch]),
            )

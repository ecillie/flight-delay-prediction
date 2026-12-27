import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import chain

from flightdelay.ingestion.common.domain import (
    Downloader,
    NetworkOptions,
    RequestParams,
)
from flightdelay.ingestion.weather.schemas import WeatherResponse
from flightdelay.ingestion.weather.transforms import (
    prepare_weather_batches,
    read_stored_batches,
)
from flightdelay.storage.domain import Partition
from flightdelay.storage.errors import DataValidationError, IntegrityError
from flightdelay.storage.policy import (
    expected_weather_rows,
    find_partition_violation,
    record_covers_period,
)
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store, audit_record

logger = logging.getLogger(__name__)


@dataclass(slots=True, kw_only=True, frozen=True)
class WeatherSlice:
    parameters: RequestParams
    body: bytes
    response: WeatherResponse


def fetch_weather(
    downloader: Downloader,
    url: str,
    latitude: float,
    longitude: float,
    start: date,
    end: date,
) -> WeatherSlice:
    parameters: RequestParams = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": (
            "temperature_2m,precipitation,rain,snowfall,wind_speed_10m,"
            "wind_gusts_10m,visibility,cloud_cover"
        ),
        "timezone": "auto",
    }
    body = downloader.fetch(url, parameters)
    return WeatherSlice(
        parameters=parameters,
        body=body,
        response=WeatherResponse.model_validate_json(body),
    )


def find_extendable_record(
    store: Store, partition: Partition, through: date | None
) -> PartitionRecord | None:
    record = store.manifest.get(partition)
    if record is None or record_covers_period(partition, record, through):
        return None
    store.fetch((record,))
    try:
        audit_record(store, record)
    except IntegrityError as error:
        logger.warning("Refetching damaged weather %s: %s", partition.key, error)
        return None
    return record


def collect_weather(
    store: Store,
    downloader: Downloader,
    partition: Partition,
    latitude: float,
    longitude: float,
    *,
    options: NetworkOptions | None = None,
    force: bool = False,
    through: date | None = None,
) -> PartitionRecord:
    settings = options if options is not None else NetworkOptions()
    if error := find_partition_violation(partition):
        raise error
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise DataValidationError(dataset="weather", reason="invalid coordinates")
    if not force and store.is_complete(partition, through):
        logger.info("Skipping completed weather %s", partition.key)
        record = store.manifest.get(partition)
        assert record is not None
        return record
    first_day = date(partition.year_value, 1, 1)
    last_day = date(partition.year_value, 12, 31) if through is None else through
    stored = None if force else find_extendable_record(store, partition, through)
    start = first_day
    if stored is not None:
        start += timedelta(days=stored.rows // 24)
    fetched = fetch_weather(
        downloader, settings.weather_url, latitude, longitude, start, last_day
    )
    prior = None if stored is None else json.loads(stored.provenance_json)
    offset = fetched.response.utc_offset_seconds
    if prior is not None and prior.get("utc_offset_seconds") != offset:
        logger.info("Refetching weather %s: UTC offset changed", partition.key)
        stored, prior = None, None
        fetched = fetch_weather(
            downloader,
            settings.weather_url,
            latitude,
            longitude,
            first_day,
            last_day,
        )
    response = fetched.response
    pairs = prepare_weather_batches(
        response, partition, latitude, longitude, store.options.batch_rows
    )
    provenance: dict[str, object] = {
        "provider": "Open-Meteo",
        "url": settings.weather_url,
        "request": {**fetched.parameters, "start_date": first_day.isoformat()},
        "source_sha256": hashlib.sha256(fetched.body).hexdigest(),
        "timezone": response.timezone,
        "timezone_abbreviation": response.timezone_abbreviation,
        "utc_offset_seconds": response.utc_offset_seconds,
    }
    if stored is not None:
        kept = read_stored_batches(
            store.resolve(stored.raw.relative_path),
            store.resolve(stored.cleaned.relative_path),
            store.options.batch_rows,
        )
        pairs = chain(kept, pairs)
        provenance["prior"] = prior
    return store.publish(
        partition,
        pairs,
        force=force,
        through=through,
        expected_rows=expected_weather_rows(partition.year_value),
        provenance=provenance,
    )

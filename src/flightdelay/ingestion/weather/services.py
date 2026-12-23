import hashlib
import logging

from flightdelay.ingestion.common.domain import (
    Downloader,
    NetworkOptions,
    RequestParams,
)
from flightdelay.ingestion.weather.schemas import WeatherResponse
from flightdelay.ingestion.weather.transforms import prepare_weather_batches
from flightdelay.storage.domain import Partition
from flightdelay.storage.errors import DataValidationError
from flightdelay.storage.policy import expected_weather_rows, find_partition_violation
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store

logger = logging.getLogger(__name__)


def collect_weather(
    store: Store,
    downloader: Downloader,
    partition: Partition,
    latitude: float,
    longitude: float,
    *,
    options: NetworkOptions | None = None,
    force: bool = False,
) -> PartitionRecord:
    settings = options if options is not None else NetworkOptions()
    if error := find_partition_violation(partition):
        raise error
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise DataValidationError(dataset="weather", reason="invalid coordinates")
    if not force and store.is_complete(partition):
        logger.info("Skipping completed weather %s", partition.key)
        record = store.manifest.get(partition)
        assert record is not None
        return record
    parameters: RequestParams = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": f"{partition.year}-01-01",
        "end_date": f"{partition.year}-12-31",
        "hourly": (
            "temperature_2m,precipitation,rain,snowfall,wind_speed_10m,"
            "wind_gusts_10m,visibility,cloud_cover"
        ),
        "timezone": "auto",
    }
    body = downloader.fetch(settings.weather_url, parameters)
    response = WeatherResponse.model_validate_json(body)
    pairs = prepare_weather_batches(
        response, partition, latitude, longitude, store.options.batch_rows
    )
    return store.publish(
        partition,
        pairs,
        force=force,
        expected_rows=expected_weather_rows(partition.year_value),
        provenance={
            "provider": "Open-Meteo",
            "url": settings.weather_url,
            "request": dict(parameters),
            "source_sha256": hashlib.sha256(body).hexdigest(),
            "timezone": response.timezone,
            "timezone_abbreviation": response.timezone_abbreviation,
            "utc_offset_seconds": response.utc_offset_seconds,
        },
    )

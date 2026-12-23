import hashlib
import logging
from contextlib import closing

from flightdelay.ingestion.airports.transforms import prepare_airport_pair
from flightdelay.ingestion.common.domain import Downloader, NetworkOptions
from flightdelay.storage.analytics import (
    committed_records,
    open_analytics,
    register_dataset,
)
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.errors import DataValidationError, MissingDatasetError
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store

logger = logging.getLogger(__name__)


def get_airport_codes(store: Store) -> tuple[str, ...]:
    if len(committed_records(store, Dataset.FLIGHTS)) == 0:
        raise MissingDatasetError(dataset="flights")
    with closing(open_analytics(store)) as connection:
        register_dataset(
            store,
            connection,
            Dataset.FLIGHTS,
            "raw_ontime_flights",
            committed_records(store, Dataset.FLIGHTS),
        )
        rows = connection.execute(
            "SELECT Origin AS airport_code FROM raw_ontime_flights "
            "WHERE Origin IS NOT NULL UNION SELECT Dest FROM raw_ontime_flights "
            "WHERE Dest IS NOT NULL ORDER BY airport_code"
        ).fetchall()
    return tuple(row[0] for row in rows)


def get_stored_airport_codes(store: Store) -> frozenset[str]:
    with closing(open_analytics(store)) as connection:
        register_dataset(
            store,
            connection,
            Dataset.AIRPORTS,
            "airports",
            committed_records(store, Dataset.AIRPORTS),
        )
        rows = connection.execute("SELECT airport_code FROM airports").fetchall()
    return frozenset(row[0] for row in rows)


def collect_airports(
    store: Store,
    downloader: Downloader,
    *,
    options: NetworkOptions | None = None,
    force: bool = False,
) -> PartitionRecord:
    settings = options if options is not None else NetworkOptions()
    partition = Partition(dataset=Dataset.AIRPORTS)
    codes = get_airport_codes(store)
    prior = store.manifest.get(partition)
    if prior is not None and not force and store.is_complete(partition):
        if get_stored_airport_codes(store).issuperset(codes):
            return prior
    payload = downloader.fetch(settings.airports_url)
    logger.info("Preparing airport reference for %s codes", len(codes))
    pair = prepare_airport_pair(payload, codes)
    return store.publish(
        partition,
        (pair,),
        force=True,
        expected_rows=len(codes),
        provenance={
            "provider": "OurAirports",
            "url": settings.airports_url,
            "source_sha256": hashlib.sha256(payload).hexdigest(),
            "airport_codes": codes,
        },
    )


def airport_coordinates(
    store: Store, airport: str | None = None
) -> tuple[tuple[str, float, float], ...]:
    if len(committed_records(store, Dataset.AIRPORTS)) == 0:
        raise MissingDatasetError(dataset="airports")
    with closing(open_analytics(store)) as connection:
        register_dataset(
            store,
            connection,
            Dataset.AIRPORTS,
            "airports",
            committed_records(store, Dataset.AIRPORTS),
        )
        rows = connection.execute(
            "SELECT airport_code, latitude, longitude FROM airports "
            "WHERE latitude IS NOT NULL AND longitude IS NOT NULL ORDER BY airport_code"
        ).fetchall()
    selected = tuple(row for row in rows if airport is None or row[0] == airport)
    if airport is not None and len(selected) == 0:
        raise DataValidationError(
            dataset="airports", reason=f"no coordinates for {airport}"
        )
    return selected

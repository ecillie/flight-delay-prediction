import hashlib
import json
import logging
from contextlib import closing

import pyarrow as pa

from flightdelay.ingestion.airports.transforms import (
    append_airport_rows,
    prepare_airport_pair,
)
from flightdelay.ingestion.common.domain import Downloader, NetworkOptions
from flightdelay.storage.analytics import (
    committed_records,
    open_analytics,
    register_dataset,
)
from flightdelay.storage.domain import BatchPair, Dataset, Partition
from flightdelay.storage.errors import DataValidationError, MissingDatasetError
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store

logger = logging.getLogger(__name__)


def get_airport_codes(
    store: Store, records: tuple[PartitionRecord, ...]
) -> tuple[str, ...]:
    with closing(open_analytics(store)) as connection:
        register_dataset(
            store,
            connection,
            Dataset.FLIGHTS,
            "raw_ontime_flights",
            records,
        )
        rows = connection.execute(
            "SELECT Origin AS airport_code FROM raw_ontime_flights "
            "WHERE Origin IS NOT NULL UNION SELECT Dest FROM raw_ontime_flights "
            "WHERE Dest IS NOT NULL ORDER BY airport_code"
        ).fetchall()
    return tuple(row[0] for row in rows)


def get_stored_airports(store: Store) -> pa.Table:
    with closing(open_analytics(store)) as connection:
        register_dataset(
            store,
            connection,
            Dataset.AIRPORTS,
            "airports",
            committed_records(store, Dataset.AIRPORTS),
        )
        return connection.sql("SELECT * FROM airports").to_arrow_table()


def get_stored_airport_codes(store: Store) -> frozenset[str]:
    return frozenset(get_stored_airports(store).column("airport_code").to_pylist())


def read_flight_generations(record: PartitionRecord) -> dict[str, str]:
    return json.loads(record.provenance_json).get("flight_generations", {})


def record_read_flights(
    store: Store, kept: PartitionRecord, generations: dict[str, str]
) -> PartitionRecord:
    table = get_stored_airports(store)
    provenance = json.loads(kept.provenance_json)
    return store.publish(
        Partition(dataset=Dataset.AIRPORTS),
        (BatchPair(raw=table, cleaned=table),),
        force=True,
        expected_rows=table.num_rows,
        provenance=provenance | {"flight_generations": generations},
    )


def collect_airports(
    store: Store,
    downloader: Downloader,
    *,
    options: NetworkOptions | None = None,
    force: bool = False,
) -> PartitionRecord:
    settings = options if options is not None else NetworkOptions()
    partition = Partition(dataset=Dataset.AIRPORTS)
    flights = committed_records(store, Dataset.FLIGHTS)
    if len(flights) == 0:
        raise MissingDatasetError(dataset="flights")
    prior = store.manifest.get(partition)
    kept = None if force or not store.is_complete(partition) else prior
    seen = {} if kept is None else read_flight_generations(kept)
    unread = tuple(
        record
        for record in flights
        if seen.get(record.partition_key) != record.generation
    )
    if kept is not None and len(unread) == 0:
        return kept
    codes = get_airport_codes(store, unread)
    covered = frozenset() if kept is None else get_stored_airport_codes(store)
    added = tuple(code for code in codes if code not in covered)
    generations = {record.partition_key: record.generation for record in flights}
    if kept is not None and len(added) == 0:
        if store.remote is None:
            return kept
        return record_read_flights(store, kept, generations)
    payload = downloader.fetch(settings.airports_url)
    logger.info("Preparing airport reference for %s codes", len(added))
    pair = prepare_airport_pair(payload, added)
    provenance: dict[str, object] = {
        "provider": "OurAirports",
        "url": settings.airports_url,
        "source_sha256": hashlib.sha256(payload).hexdigest(),
        "airport_codes": added,
        "flight_generations": generations,
    }
    if kept is not None:
        pair = append_airport_rows(get_stored_airports(store), pair)
        provenance["prior"] = json.loads(kept.provenance_json)
    return store.publish(
        partition,
        (pair,),
        force=True,
        expected_rows=len(covered) + len(added),
        provenance=provenance,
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

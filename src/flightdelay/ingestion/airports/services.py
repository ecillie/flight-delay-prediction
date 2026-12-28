import hashlib
import json
import logging
from contextlib import closing
from dataclasses import dataclass
from functools import partial

import pyarrow as pa

from flightdelay.ingestion.airports.transforms import (
    append_airport_rows,
    prepare_airport_pair,
)
from flightdelay.ingestion.common.domain import Downloader, NetworkOptions
from flightdelay.ingestion.common.run import RunOptions, parse_month
from flightdelay.ingestion.on_time.shared import SharedOpener, SharedSource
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


@dataclass(slots=True, kw_only=True, frozen=True)
class MonthAirports:
    period: str
    sha256: str
    codes: frozenset[str]


def read_month_airports(source: SharedSource, period: str) -> MonthAirports:
    month = parse_month(period)
    shared = source.read_month(
        Partition(dataset=Dataset.FLIGHTS, year=month.year, month=month.month)
    )
    codes = frozenset(shared.table.column("Origin").to_pylist())
    codes |= frozenset(shared.table.column("Dest").to_pylist())
    return MonthAirports(
        period=period, sha256=shared.record.sha256, codes=codes - {None}
    )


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


def read_shared_months(record: PartitionRecord) -> dict[str, str]:
    return json.loads(record.provenance_json).get("shared_months", {})


def record_read_months(
    store: Store, kept: PartitionRecord, shared_months: dict[str, str]
) -> PartitionRecord:
    table = get_stored_airports(store)
    provenance = json.loads(kept.provenance_json)
    provenance.pop("flight_generations", None)
    return store.publish(
        Partition(dataset=Dataset.AIRPORTS),
        (BatchPair(raw=table, cleaned=table),),
        force=True,
        expected_rows=table.num_rows,
        provenance=provenance | {"shared_months": shared_months},
    )


def collect_airports(
    store: Store,
    downloader: Downloader,
    open_source: SharedOpener,
    *,
    options: NetworkOptions | None = None,
    force: bool = False,
) -> PartitionRecord:
    settings = options if options is not None else NetworkOptions()
    partition = Partition(dataset=Dataset.AIRPORTS)
    source = open_source()
    published = source.list_months(RunOptions().first_month.year)
    if len(published) == 0:
        raise MissingDatasetError(dataset="flights")
    prior = store.manifest.get(partition)
    kept = None if force or not store.is_complete(partition) else prior
    seen = {} if kept is None else read_shared_months(kept)
    unread = tuple(
        record.period
        for record in published
        if seen.get(record.period) != record.sha256
    )
    if kept is not None and len(unread) == 0:
        return kept
    months = tuple(map(partial(read_month_airports, source), unread))
    codes = sorted(frozenset().union(*(month.codes for month in months)))
    covered = frozenset() if kept is None else get_stored_airport_codes(store)
    added = tuple(code for code in codes if code not in covered)
    shared_months = {record.period: record.sha256 for record in published}
    shared_months |= {month.period: month.sha256 for month in months}
    if kept is not None and len(added) == 0:
        return record_read_months(store, kept, shared_months)
    payload = downloader.fetch(settings.airports_url)
    logger.info("Preparing airport reference for %s codes", len(added))
    pair = prepare_airport_pair(payload, added)
    provenance: dict[str, object] = {
        "provider": "OurAirports",
        "url": settings.airports_url,
        "source_sha256": hashlib.sha256(payload).hexdigest(),
        "airport_codes": added,
        "shared_months": shared_months,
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

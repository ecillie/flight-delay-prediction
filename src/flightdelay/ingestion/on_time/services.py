import hashlib
import logging
from collections.abc import Generator, Iterable

import pandas as pd

from flightdelay.ingestion.common.domain import (
    Downloader,
    NetworkOptions,
)
from flightdelay.ingestion.on_time.transforms import (
    JoinOptions,
    MarketingJoin,
    flight_csv_frames,
    prepare_flight_batches,
    read_marketing_join,
)
from flightdelay.storage.domain import Partition
from flightdelay.storage.errors import DataValidationError
from flightdelay.storage.policy import find_partition_violation
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store

logger = logging.getLogger(__name__)


def create_archive_url(
    options: NetworkOptions, partition: Partition, *, marketing: bool
) -> str:
    prefix = "On_Time_Reporting_Carrier_On_Time_Performance_1987_present"
    if marketing:
        beginning = "Beginning_January_2018"
        if (partition.year, partition.month) == (2023, 12):
            beginning = f"({beginning})"
        prefix = f"On_Time_Marketing_Carrier_On_Time_Performance_{beginning}"
    name = f"{prefix}_{partition.year}_{partition.month}.zip"
    return f"{options.bts_url}/{name}"


def join_recording_unmatched(
    join: MarketingJoin,
    frames: Iterable[pd.DataFrame],
    provenance: dict[str, object],
    partition: Partition,
) -> Generator[pd.DataFrame]:
    yield from join.join_frames(frames)
    provenance["unmatched_rows"] = join.unmatched_rows
    logger.info(
        "Flights %s: %d of %d rows have no marketing match",
        partition.key,
        join.unmatched_rows,
        join.total_rows,
    )


def collect_flights(
    store: Store,
    downloader: Downloader,
    partition: Partition,
    *,
    options: NetworkOptions | None = None,
    join_options: JoinOptions | None = None,
    force: bool = False,
) -> PartitionRecord:
    settings = options if options is not None else NetworkOptions()
    if error := find_partition_violation(partition):
        raise error
    if not force and store.is_complete(partition):
        logger.info("Skipping completed flights %s", partition.key)
        record = store.manifest.get(partition)
        assert record is not None
        return record
    prior = store.manifest.get(partition)
    if prior is not None and prior.legacy_rows > 0:
        raise DataValidationError(
            dataset="flights",
            reason=(
                "restore migrated legacy IDs from SQLite; "
                "downloading would renumber them"
            ),
        )
    marketed = partition.year_value >= 2018
    url = create_archive_url(settings, partition, marketing=marketed)
    logger.info("Downloading flights %s", partition.key)
    payload = downloader.fetch(url)
    provenance: dict[str, object] = {
        "provider": "BTS",
        "url": url,
        "source_sha256": hashlib.sha256(payload).hexdigest(),
        "identifiers": (
            "new-download source_rowid is null; source_record_number follows CSV order"
        ),
    }
    frames = flight_csv_frames(payload, store.options.batch_rows)
    if marketed:
        join = read_marketing_join(frames, options=join_options)
        reporting_url = create_archive_url(settings, partition, marketing=False)
        payload = downloader.fetch(reporting_url)
        provenance["reporting_url"] = reporting_url
        provenance["reporting_sha256"] = hashlib.sha256(payload).hexdigest()
        frames = join_recording_unmatched(
            join,
            flight_csv_frames(payload, store.options.batch_rows),
            provenance,
            partition,
        )
    return store.publish(
        partition,
        prepare_flight_batches(frames, partition),
        force=force,
        provenance=provenance,
    )

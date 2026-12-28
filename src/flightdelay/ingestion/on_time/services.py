import logging

from flightdelay.ingestion.on_time.carriers import CarrierOptions, find_year_violation
from flightdelay.ingestion.on_time.shared import SharedOpener
from flightdelay.ingestion.on_time.transforms import (
    fill_reporting_columns,
    prepare_flight_batches,
)
from flightdelay.storage.domain import Partition
from flightdelay.storage.errors import DataValidationError
from flightdelay.storage.policy import find_partition_violation
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store

logger = logging.getLogger(__name__)


def collect_flights(
    store: Store,
    open_source: SharedOpener,
    partition: Partition,
    *,
    carriers: CarrierOptions | None = None,
    force: bool = False,
) -> PartitionRecord:
    settings = carriers if carriers is not None else CarrierOptions()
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
                "loading the shared month would renumber them"
            ),
        )
    year = partition.year_value
    if error := find_year_violation(year, settings):
        raise error
    logger.info("Reading shared flights %s", partition.key)
    month = open_source().read_month(partition)
    batches = month.table.to_batches(max_chunksize=store.options.batch_rows)
    frames = (
        fill_reporting_columns(batch.to_pandas(), year, settings) for batch in batches
    )
    return store.publish(
        partition,
        prepare_flight_batches(frames, partition),
        force=force,
        provenance={
            "provider": "BTS",
            "url": month.record.url,
            "sha256": month.record.sha256,
            "source_sha256": month.record.source_sha256,
            "downloaded_at": month.record.downloaded_at,
            "shared_path": month.path,
            "identifiers": (
                "source_rowid is null; source_record_number follows shared file order"
            ),
        },
    )

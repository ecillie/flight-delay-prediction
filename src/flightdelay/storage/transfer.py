"""Take in partition files and records copied from another store."""

import os
import re
from collections.abc import Iterable
from pathlib import Path

from flightdelay.storage.domain import Partition
from flightdelay.storage.errors import IntegrityError
from flightdelay.storage.policy import find_partition_violation
from flightdelay.storage.schemas import FileInfo, PartitionRecord
from flightdelay.storage.store import Store, record_is_current, writer_lock
from flightdelay.storage.util import (
    file_hash,
    sync_directory,
    sync_directory_chain,
    sync_file,
)


def record_partition(record: PartitionRecord) -> Partition:
    return Partition(
        dataset=record.dataset,
        year=record.year,
        month=record.month,
        airport=record.airport,
    )


def find_location_violation(
    store: Store, record: PartitionRecord
) -> IntegrityError | None:
    manifest_path = store.options.manifest_path
    partition = record_partition(record)
    if find_partition_violation(partition):
        return IntegrityError(path=manifest_path, reason="invalid record partition")
    if record.partition_key != partition.key:
        return IntegrityError(path=manifest_path, reason="record key mismatch")
    if re.fullmatch(r"[0-9a-f]{32}", record.generation) is None:
        return IntegrityError(path=manifest_path, reason="invalid record generation")
    for layer, info in (("raw", record.raw), ("cleaned", record.cleaned)):
        expected = "/".join(
            (layer, *partition.directories, f"{record.generation}.parquet")
        )
        if info.relative_path != expected:
            return IntegrityError(
                path=Path(info.relative_path), reason="unexpected record file location"
            )
    return None


def check_locations(store: Store, records: tuple[PartitionRecord, ...]) -> None:
    for record in records:
        if error := find_location_violation(store, record):
            raise error


def file_is_present(store: Store, info: FileInfo) -> bool:
    path = store.resolve(info.relative_path)
    if not path.is_file():
        return False
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns) == (info.size_bytes, info.mtime_ns)


def find_missing_files(
    store: Store, records: Iterable[PartitionRecord]
) -> tuple[FileInfo, ...]:
    incoming = tuple(records)
    check_locations(store, incoming)
    return tuple(
        info
        for record in incoming
        for info in (record.raw, record.cleaned)
        if not file_is_present(store, info)
    )


def place_file(store: Store, info: FileInfo, source: Path) -> None:
    target = store.resolve(info.relative_path)
    if source.stat().st_size != info.size_bytes:
        raise IntegrityError(path=source, reason="size mismatch")
    if file_hash(source) != info.sha256:
        raise IntegrityError(path=source, reason="checksum mismatch")
    os.utime(source, ns=(info.mtime_ns, info.mtime_ns))
    sync_file(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(source, target)
    sync_directory_chain(target.parent, store.options.root)


def adopt_records(store: Store, records: Iterable[PartitionRecord]) -> None:
    incoming = tuple(records)
    with writer_lock(store.options):
        check_locations(store, incoming)
        if not all(record_is_current(store, record) for record in incoming):
            raise IntegrityError(
                path=store.options.manifest_path,
                reason="missing or modified partition files",
            )
        for record in incoming:
            if store.manifest.get(record_partition(record)) != record:
                store.manifest.commit(record)
        sync_directory(store.options.manifest_path.parent)

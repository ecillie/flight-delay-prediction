import re
from collections.abc import Iterable
from operator import attrgetter
from pathlib import PurePosixPath

from flightdelay.databricks.domain import (
    Blocker,
    BlockerReason,
    RemoteFile,
    VolumeOptions,
    VolumePlan,
    WantedFile,
)
from flightdelay.storage.analytics import committed_records
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.errors import IntegrityError
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store, record_is_current


def find_partition(path: str, options: VolumeOptions) -> Partition | None:
    year = r"year=(?P<year>[0-9]{4})"
    name = r"[^/]+\.parquet"
    layouts = {
        Dataset.FLIGHTS: (
            rf"{re.escape(options.flights_folder)}/{year}/"
            rf"month=(?P<month>0[1-9]|1[0-2])/{name}"
        ),
        Dataset.WEATHER_YEAR: (
            rf"{re.escape(options.weather_folder)}/{year}/"
            rf"(?:compacted|airport=[A-Z0-9]{{3}})/{name}"
        ),
        Dataset.AIRPORTS: rf"{re.escape(options.airports_folder)}/{name}",
    }
    for dataset, layout in layouts.items():
        if found := re.fullmatch(layout, path):
            fields = found.groupdict()
            year_value, month = fields.get("year"), fields.get("month")
            return Partition(
                dataset=dataset,
                year=None if year_value is None else int(year_value),
                month=None if month is None else int(month),
            )
    return None


def get_wanted_file(store: Store, record: PartitionRecord) -> WantedFile:
    if not record_is_current(store, record):
        raise IntegrityError(
            path=store.options.manifest_path,
            reason="missing or modified partition files",
        )
    relative = PurePosixPath(record.raw.relative_path)
    return WantedFile(
        local_path=store.resolve(record.raw.relative_path),
        volume_path=relative.relative_to("raw").as_posix(),
        size_bytes=record.raw.size_bytes,
    )


def list_wanted_files(store: Store) -> tuple[WantedFile, ...]:
    return tuple(
        get_wanted_file(store, record)
        for dataset in (Dataset.FLIGHTS, Dataset.WEATHER, Dataset.AIRPORTS)
        for record in committed_records(store, dataset)
    )


def find_blocker(
    remote: RemoteFile, held: frozenset[Partition], options: VolumeOptions
) -> Blocker | None:
    partition = find_partition(remote.path, options)
    if partition is None:
        return Blocker(path=remote.path, reason=BlockerReason.PATH_FITS_NO_PARTITION)
    if partition not in held:
        return Blocker(path=remote.path, reason=BlockerReason.PARTITION_NOT_IN_STORE)
    return None


def plan_volume_changes(
    wanted: Iterable[WantedFile],
    remote: Iterable[RemoteFile],
    options: VolumeOptions | None = None,
) -> VolumePlan:
    settings = options if options is not None else VolumeOptions()
    files = {file.volume_path: file for file in wanted}
    listed = {file.path: file for file in remote}
    held = frozenset(
        partition for path in files if (partition := find_partition(path, settings))
    )
    extras = tuple(listed[path] for path in sorted(listed.keys() - files.keys()))
    blockers = tuple(
        blocker for extra in extras if (blocker := find_blocker(extra, held, settings))
    )
    if len(blockers) > 0:
        return VolumePlan(blockers=blockers)
    sizes = {path: file.size_bytes for path, file in listed.items()}
    uploads = tuple(
        file
        for file in sorted(files.values(), key=attrgetter("volume_path"))
        if sizes.get(file.volume_path) != file.size_bytes
    )
    return VolumePlan(uploads=uploads, deletions=extras)

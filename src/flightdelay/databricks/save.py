"""Save a local store as the next state."""

import logging
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from databricks.sdk.service.files import DirectoryEntry

from flightdelay.databricks.errors import (
    NewerStateError,
    VolumeAction,
    VolumeMismatchError,
)
from flightdelay.databricks.restore import TransferOptions, get_state_path
from flightdelay.databricks.services import list_entries, translate_failures
from flightdelay.databricks.state import (
    StateFiles,
    StateOptions,
    StateVersion,
    add_state,
    find_latest_number,
    select_state_records,
)
from flightdelay.storage.errors import IntegrityError
from flightdelay.storage.schemas import FileInfo, PartitionRecord
from flightdelay.storage.store import Store

logger = logging.getLogger(__name__)


class DamagedStateError(Exception):
    def __init__(self, *, paths: tuple[str, ...]) -> None:
        super().__init__(f"stored state files have the wrong size: {', '.join(paths)}")
        self.paths = paths


@dataclass(slots=True, kw_only=True, frozen=True)
class SaveResult:
    version: StateVersion
    uploaded: int
    already_present: int
    added: bool


@dataclass(slots=True, kw_only=True, frozen=True)
class Upload:
    source: Path
    target: str
    size_bytes: int
    overwrite: bool


@dataclass(slots=True, kw_only=True, frozen=True)
class FolderListing:
    files: StateFiles

    def __call__(self, folder: str) -> tuple[DirectoryEntry, ...]:
        return list_entries(self.files, folder, absent_is_empty=True)


@dataclass(slots=True, kw_only=True, frozen=True)
class FileUpload:
    files: StateFiles
    stopped: Event

    def __call__(self, upload: Upload) -> None:
        if self.stopped.is_set():
            return
        folder = upload.target.rpartition("/")[0]
        try:
            with translate_failures(VolumeAction.CREATE_DIRECTORY, folder):
                self.files.create_directory(folder)
            with translate_failures(VolumeAction.UPLOAD, upload.target):
                self.files.upload_from(
                    upload.target, str(upload.source), overwrite=upload.overwrite
                )
        except BaseException:
            self.stopped.set()
            raise


def map_state_files(
    records: Iterable[PartitionRecord], options: StateOptions
) -> dict[str, FileInfo]:
    return {
        get_state_path(info, options): info
        for record in records
        for info in (record.raw, record.cleaned)
    }


def list_state_sizes(
    files: StateFiles, paths: Iterable[str], transfer: TransferOptions
) -> dict[str, int]:
    folders = sorted({path.rpartition("/")[0] for path in paths})
    with ThreadPoolExecutor(max_workers=transfer.workers) as pool:
        listings = pool.map(FolderListing(files=files), folders)
        return {
            entry.path or "": entry.file_size or 0
            for entries in listings
            for entry in entries
            if not entry.is_directory
        }


def find_unsaved_paths(
    wanted: dict[str, FileInfo], listed: dict[str, int]
) -> tuple[str, ...]:
    return tuple(
        sorted(
            path for path, info in wanted.items() if listed.get(path) != info.size_bytes
        )
    )


def plan_uploads(
    store: Store,
    wanted: dict[str, FileInfo],
    listed: dict[str, int],
    kept: dict[str, FileInfo],
) -> tuple[Upload, ...]:
    unsaved = find_unsaved_paths(wanted, listed)
    damaged = tuple(path for path in unsaved if path in listed and path in kept)
    if len(damaged) > 0:
        raise DamagedStateError(paths=damaged)
    return tuple(
        Upload(
            source=store.resolve(wanted[path].relative_path),
            target=path,
            size_bytes=wanted[path].size_bytes,
            overwrite=path in listed,
        )
        for path in unsaved
    )


def upload_state_files(
    files: StateFiles, uploads: tuple[Upload, ...], transfer: TransferOptions
) -> None:
    stopped = Event()
    with ThreadPoolExecutor(max_workers=transfer.workers) as pool:
        send = FileUpload(files=files, stopped=stopped)
        futures = [pool.submit(send, upload) for upload in uploads]
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                future.result()
                if done % transfer.progress_interval == 0:
                    logger.info("uploaded %d of %d files", done, len(uploads))
        finally:
            stopped.set()


def save_state(
    store: Store,
    files: StateFiles,
    *,
    after: StateVersion | None,
    options: StateOptions | None = None,
    transfer: TransferOptions | None = None,
) -> SaveResult:
    settings = options if options is not None else StateOptions()
    transfers = transfer or TransferOptions()
    expected = None if after is None else after.number
    latest = find_latest_number(files, settings)
    if latest != expected:
        raise NewerStateError(number=max(latest or 0, expected or 0))
    records = select_state_records(store.manifest.records())
    if after is not None and set(records) == set(after.records):
        logger.info("nothing new to save since state %d", after.number)
        return SaveResult(
            version=after, uploaded=0, already_present=2 * len(records), added=False
        )
    if not all(store.is_available(record) for record in records):
        raise IntegrityError(
            path=store.options.manifest_path,
            reason="missing or modified partition files",
        )
    wanted = map_state_files(records, settings)
    kept = map_state_files(() if after is None else after.records, settings)
    listed = list_state_sizes(files, wanted, transfers)
    uploads = plan_uploads(store, wanted, listed, kept)
    logger.info(
        "saving state %d: %d files, %.1f MB to upload",
        1 if expected is None else expected + 1,
        len(uploads),
        sum(upload.size_bytes for upload in uploads) / 1_000_000,
    )
    upload_state_files(files, uploads, transfers)
    differing = find_unsaved_paths(wanted, list_state_sizes(files, wanted, transfers))
    if len(differing) > 0:
        raise VolumeMismatchError(paths=differing)
    version = add_state(files, records, after=expected, options=settings)
    result = SaveResult(
        version=version,
        uploaded=len(uploads),
        already_present=len(wanted) - len(uploads),
        added=True,
    )
    logger.info(
        "saved state %d: %d files uploaded, %d already present",
        version.number,
        result.uploaded,
        result.already_present,
    )
    return result

"""Restore the stored state into a local store."""

import logging
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from flightdelay.databricks.errors import VolumeAction
from flightdelay.databricks.services import translate_failures
from flightdelay.databricks.state import (
    StateFiles,
    StateOptions,
    StateVersion,
    read_latest_state,
)
from flightdelay.storage.errors import StorageSpaceError
from flightdelay.storage.schemas import FileInfo, PartitionRecord
from flightdelay.storage.store import Store
from flightdelay.storage.transfer import adopt_records, find_missing_files, place_file

logger = logging.getLogger(__name__)


class NoStoredStateError(Exception):
    def __init__(self, *, path: str) -> None:
        super().__init__(f"no stored state was found in {path}")
        self.path = path


@dataclass(slots=True, kw_only=True, frozen=True)
class TransferOptions:
    workers: int = 8
    progress_interval: int = 250


def get_state_path(info: FileInfo, options: StateOptions) -> str:
    return f"{options.root}/{info.relative_path}"


@dataclass(slots=True, kw_only=True, frozen=True)
class FileDownload:
    store: Store
    files: StateFiles
    folder: Path
    options: StateOptions
    stopped: Event

    def __call__(self, info: FileInfo) -> None:
        if self.stopped.is_set():
            return
        path = get_state_path(info, self.options)
        staged = self.folder.joinpath(info.relative_path.replace("/", "_"))
        try:
            with translate_failures(VolumeAction.DOWNLOAD, path):
                self.files.download_to(path, str(staged))
            place_file(self.store, info, staged)
        except BaseException:
            self.stopped.set()
            raise


def check_free_space(store: Store, missing: tuple[FileInfo, ...]) -> None:
    required = sum(info.size_bytes for info in missing) + store.options.min_free_bytes
    free = shutil.disk_usage(store.options.root).free
    if free < required:
        raise StorageSpaceError(available=free, required=required)


def download_files(
    store: Store,
    files: StateFiles,
    missing: tuple[FileInfo, ...],
    options: StateOptions,
    transfer: TransferOptions,
) -> None:
    stopped = Event()
    with (
        TemporaryDirectory(dir=store.options.root.joinpath(".staging")) as folder,
        ThreadPoolExecutor(max_workers=transfer.workers) as pool,
    ):
        download = FileDownload(
            store=store,
            files=files,
            folder=Path(folder),
            options=options,
            stopped=stopped,
        )
        futures = [pool.submit(download, info) for info in missing]
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                future.result()
                if done % transfer.progress_interval == 0:
                    logger.info("downloaded %d of %d files", done, len(missing))
        finally:
            stopped.set()


@dataclass(slots=True, kw_only=True, frozen=True)
class StateCopy:
    store: Store
    files: StateFiles
    records: frozenset[PartitionRecord]
    options: StateOptions = field(default_factory=StateOptions)
    transfer: TransferOptions = field(default_factory=TransferOptions)

    def holds(self, record: PartitionRecord) -> bool:
        return record in self.records

    def fetch(self, records: tuple[PartitionRecord, ...]) -> None:
        missing = find_missing_files(self.store, records)
        if len(missing) == 0:
            return
        check_free_space(self.store, missing)
        logger.info(
            "fetching %d stored files, %.1f MB",
            len(missing),
            sum(info.size_bytes for info in missing) / 1_000_000,
        )
        download_files(self.store, self.files, missing, self.options, self.transfer)


@dataclass(slots=True, kw_only=True, frozen=True)
class RestoreResult:
    version: StateVersion
    remote: StateCopy


def restore_state(
    store: Store, files: StateFiles, options: StateOptions | None = None
) -> RestoreResult:
    settings = options if options is not None else StateOptions()
    version = read_latest_state(files, settings)
    if version is None:
        raise NoStoredStateError(path=settings.root)
    adopt_records(store, version.records)
    remote = StateCopy(
        store=store,
        files=files,
        records=frozenset(version.records),
        options=settings,
    )
    logger.info("read state %d: %d partitions", version.number, len(version.records))
    return RestoreResult(version=version, remote=remote)
